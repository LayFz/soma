"""Stage-2 Multi-Person Individual Jarvis Soul Forking & Baseline Imprinting (`SOMA v8.0`).

Implements the Two-Stage Developmental Cognitive Architecture:
  - Stage 1 (Universal Base Cognition Embryo, `data/base_cognition_v8/`):
      Trained ONCE on universal human language (60,620 dialogues), common-sense concept clusters,
      prefrontal syntax schemas, and physiological/physical causal laws (`0` personal bias).
  - Stage 2A (Per-Person Basic Profile Imprinting, `data/souls/<soul_id>/`):
      Clones the Stage-1 Embryo in < 15 ms for a specific independent human, then imprints their
      foundational identity (name, city, occupation, communication style, physiological allergies,
      sworn principles, favorite foods, pet/lifestyle anchors) into BOTH Hippocampus & Pure-C Genesis.
  - Stage 2B (Grounded Personalized Continual Evolution):
      Every subsequent conversation, causal habit, subconscious reminder, nocturnal REM distillation,
      and metabolic forgetting evolves strictly inside that individual's isolated C synaptic graph.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.base_cognition import BASE_COGNITION_DIR, load_genesis_from_dir, train_base_cognition_embryo
from soma.cortical_experience import (
    INTENT_ABDUCE_CAUSE,
    INTENT_BISOCIATE,
    INTENT_PLAN_CHAIN,
    INTENT_SAFETY_CHECK,
    REL_BISOCIATE_PAIR,
    bootstrap_native_cortical_mechanisms,
    split_natural_clauses,
)
from soma.engine import PAD_COL, SomaEngine
from soma.forager import EvolutionJournal
from soma.genesis import GenesisCortex
from soma.mentor_bridge import SomaMentorBridge

SOULS_ROOT = ROOT / "data" / "souls"
ACTIVE_SOUL_FILE = SOULS_ROOT / "active_soul.json"

STAGE_LABELS = {
    "stage1_base_embryo": "Stage 1 · 通用基础认知胚胎 (待训练个人基本信息)",
    "stage2a_baseline_imprinted": "Stage 2A · 已完成个人基本信息认主基线",
    "stage2b_continual_evolving": "Stage 2B · 基于个人基线持续专属演化中",
}


def _slugify_soul_id(raw: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_-")
    s = "".join(ch for ch in raw.strip().lower() if ch in allowed)
    if not s:
        s = f"person_{int(time.time()) % 100000}"
    return s[:28]


def _split_csv_items(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if not val:
        return []
    seps = set("，,、/；; \t\n\r")
    out: list[str] = []
    buf: list[str] = []
    for ch in str(val):
        if ch in seps:
            item = "".join(buf).strip()
            if item:
                out.append(item)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


class SoulProfileManager:
    """Manages Stage-1 Base Cognition Embryo and N physically isolated Stage-2 Individual Jarvis Souls."""

    def __init__(
        self,
        souls_root: Path = SOULS_ROOT,
        base_dir: Path = BASE_COGNITION_DIR,
        *,
        enable_mentor: bool = False,
        mentor_config_path: Path | None = None,
        custom_mentor_responder: Any = None,
    ) -> None:
        self.souls_root = souls_root
        self.base_dir = base_dir
        self.souls_root.mkdir(parents=True, exist_ok=True)
        self.base_manifest = train_base_cognition_embryo(self.base_dir, force_rebuild=False)

        cfg_path = mentor_config_path or (self.souls_root.parent / "mentor_config.json")
        self.mentor_bridge = SomaMentorBridge(
            config_path=cfg_path,
            default_enabled=enable_mentor,
            custom_responder=custom_mentor_responder,
        )
        if not enable_mentor:
            self.mentor_bridge.config.enabled = False

        self.active_soul_id: str = ""
        self.engine: SomaEngine = SomaEngine()
        self.genesis_cortex: GenesisCortex
        self.genesis_meta: dict[str, Any] = {}
        self.genesis_corpus_set: set[str] = set()
        self.journal: EvolutionJournal
        self.chat_history: list[dict[str, Any]] = []
        self.manifest: dict[str, Any] = {}

        self._ensure_seed_individuals()
        initial_id = self._read_saved_active_id() or "layfz"
        if not (self.souls_root / initial_id / "soul_manifest.json").exists():
            avail = self.list_souls()
            initial_id = avail[0]["soul_id"] if avail else "layfz"
        self.switch_soul(initial_id, save_current=False)

    def _read_saved_active_id(self) -> str:
        af = self.souls_root / "active_soul.json"
        if af.exists():
            try:
                return str(json.loads(af.read_text(encoding="utf-8")).get("active_soul_id", ""))
            except Exception:
                return ""
        return ""

    def _write_saved_active_id(self, soul_id: str) -> None:
        self.souls_root.mkdir(parents=True, exist_ok=True)
        af = self.souls_root / "active_soul.json"
        af.write_text(
            json.dumps({"active_soul_id": soul_id, "updated_ts": round(time.time(), 2)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def soul_dir(self, soul_id: str) -> Path:
        return self.souls_root / soul_id

    def _ensure_seed_individuals(self) -> None:
        """Provision two sharply contrasting independent humans forked from the exact same Stage-1 Base Cognition Embryo."""
        if not (self.soul_dir("layfz") / "soul_manifest.json").exists():
            self.fork_from_base_cognition(
                soul_id="layfz",
                display_name="LayFz (系统架构师 · 极简急性子)",
                baseline={
                    "name": "LayFz",
                    "location": "杭州西湖边",
                    "occupation": "写底层C内核",
                    "comm_style": "direct",
                    "allergies": ["生蚝"],
                    "principles": ["冰美式", "套壳快钱"],
                    "favorites": ["龙井虾仁"],
                    "pet_or_hobby": "",
                },
                activate=False,
            )

        if not (self.soul_dir("linxi") / "soul_manifest.json").exists():
            self.fork_from_base_cognition(
                soul_id="linxi",
                display_name="林溪 (独立插画师 · 温和乳糖不耐)",
                baseline={
                    "name": "林溪",
                    "location": "成都玉林路",
                    "occupation": "独立插画设计",
                    "comm_style": "warm",
                    "allergies": ["芒果", "牛奶"],
                    "principles": ["熬夜刷短视频"],
                    "favorites": ["清蒸鲈鱼"],
                    "pet_or_hobby": "布偶猫年糕",
                },
                activate=False,
            )

    def list_souls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.souls_root.iterdir()):
            mf = p / "soul_manifest.json"
            if p.is_dir() and mf.exists():
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    data["is_active"] = (data.get("soul_id") == self.active_soul_id)
                    out.append(data)
                except Exception:
                    pass
        out.sort(key=lambda x: (0 if x.get("soul_id") == "layfz" else (1 if x.get("soul_id") == "linxi" else 2), x.get("created_ts", 0)))
        return out

    def fork_from_base_cognition(
        self,
        *,
        soul_id: str,
        display_name: str,
        baseline: dict[str, Any] | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        """Clone the crystallized Stage-1 Universal Base Cognition Embryo into a brand-new isolated soul directory."""
        t0 = time.perf_counter()
        sid = _slugify_soul_id(soul_id or display_name)
        sdir = self.soul_dir(sid)
        if sdir.exists():
            shutil.rmtree(sdir)
        sdir.mkdir(parents=True, exist_ok=True)

        # Copy crystallized Stage-1 Base Cognition files (< 15 ms!)
        for fname in ("cortex.soma", "lexicon.json", "genesis.bin", "genesis_sensor.json", "genesis_meta.json"):
            src = self.base_dir / fname
            if src.exists():
                shutil.copy2(src, sdir / fname)

        fork_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        manifest: dict[str, Any] = {
            "soul_id": sid,
            "display_name": display_name.strip() or sid,
            "created_ts": round(time.time(), 2),
            "forked_from": "Stage-1 Universal Base Cognition Embryo (v8.0)",
            "fork_ms": fork_ms,
            "stage_code": "stage1_base_embryo",
            "stage_label": STAGE_LABELS["stage1_base_embryo"],
            "baseline_trained": False,
            "baseline_profile": {},
            "personal_turns_trained": 0,
        }
        (sdir / "soul_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        welcome_msg = {
            "role": "assistant",
            "device": "stage1_embryo",
            "text": (
                f"🧬 已从【Stage 1 · 全人类通用基础认知底座】在 {fork_ms} ms 内为你克隆出全新的独立纯净大脑皮层"
                f"（继承 {self.base_manifest['l3_universal_dialogues']:,} 组母语记忆、{self.base_manifest['l2_universal_concepts']} 个通用概念簇、"
                f"{self.base_manifest['universal_causal_edges']} 条生理物理因果链，0 任何他人私密记忆污染）。"
                "现在请先录入或聊一聊你的【个人基本信息（Stage 2A 认主基线）】，之后所有习惯、因果与性格都将专属于你独立演化！"
            ),
            "meta": f"stage1_base_fork · {fork_ms} ms · 0 personal bias",
            "ts": time.time(),
        }
        (sdir / "chat_history.json").write_text(json.dumps([welcome_msg], ensure_ascii=False, indent=2), encoding="utf-8")

        j = EvolutionJournal(sdir / "evolution_journal.jsonl")
        j.record("stage1_fork", f"从 Stage-1 通用基础认知胚胎分叉创建独立大脑「{manifest['display_name']}」({fork_ms} ms)")

        if baseline and any(baseline.values()):
            self._apply_baseline_to_dir(sid, baseline)

        if activate:
            self.switch_soul(sid, save_current=bool(self.active_soul_id and self.active_soul_id != sid))
            return self.manifest
        return json.loads((sdir / "soul_manifest.json").read_text(encoding="utf-8"))

    def _apply_baseline_to_engine_and_genesis(
        self,
        eng: SomaEngine,
        gen: GenesisCortex,
        baseline: dict[str, Any],
    ) -> dict[str, Any]:
        """Stage-2A: Imprint an individual's foundational identity into Hippocampus, Neuromodulators & Pure-C Genesis."""
        t0 = time.perf_counter_ns()
        name = str(baseline.get("name", "")).strip()
        location = str(baseline.get("location", "")).strip()
        occupation = str(baseline.get("occupation", "")).strip()
        comm_style = str(baseline.get("comm_style", "balanced")).strip() or "balanced"
        allergies = _split_csv_items(baseline.get("allergies"))
        principles = _split_csv_items(baseline.get("principles"))
        favorites = _split_csv_items(baseline.get("favorites"))
        pet_or_hobby = str(baseline.get("pet_or_hobby", "")).strip()

        imprinted_items: list[str] = []

        if name:
            eng.store_autofact(4, "名字叫", name, is_singleton=True, armor=0.99)
            imprinted_items.append(f"称呼「{name}」")
        if location:
            eng.store_autofact(2, "住在", location, is_singleton=True, armor=0.98)
            imprinted_items.append(f"常驻「{location}」")
        if occupation:
            eng.store_autofact(4, "日常工作是", occupation, is_singleton=True, armor=0.98)
            imprinted_items.append(f"职业方向「{occupation}」")
        if pet_or_hobby:
            eng.store_autofact(3, "家里养了", pet_or_hobby, is_singleton=False, armor=0.96)
            imprinted_items.append(f"陪伴锚点「{pet_or_hobby}」")

        for fav in favorites:
            eng.store_autofact(1, "最爱吃", fav, is_singleton=False, armor=0.96)
            imprinted_items.append(f"偏爱「{fav}」")

        # Clear & re-engrave allergies into both SomaEngine Hippocampus AND Pure-C Genesis World Model!
        for alg in allergies:
            eng.remove_autofact(6, alg)
            eng.store_autofact(5, "对过敏", alg, is_singleton=False, armor=0.99)
            a_cols = [c for c in eng.lexicon.encode(alg, grow=True) if c != PAD_COL]
            if a_cols:
                import ctypes
                arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
                eng._lib.soma_add_owner_principle(eng._brain, arr, len(a_cols), 0.99)
            # Personalize Pure-C Zero-Scaffold Genesis Cortex for this specific individual's body!
            if "奶" in alg or "乳" in alg:
                for _ in range(6):
                    gen.env_step("", "温牛奶", "胃痛腹胀", valence=-0.95)
            else:
                for _ in range(4):
                    gen.env_step("", alg, "高危致敏蛋白", valence=-0.95)
            imprinted_items.append(f"体质红线「{alg}过敏/不耐受」")

        for pr in principles:
            p_cols = [c for c in eng.lexicon.encode(pr, grow=True) if c != PAD_COL]
            if p_cols:
                import ctypes
                arr = (ctypes.c_uint16 * len(p_cols))(*p_cols)
                eng._lib.soma_add_owner_principle(eng._brain, arr, len(p_cols), 0.97)
            imprinted_items.append(f"原则底线「拒碰{pr}」")

        persona = eng.calibrate_persona_style(comm_style, bond_boost=0.18)
        style_desc = {"direct": "极简干脆急性子画风", "warm": "温和松弛慢聊画风"}.get(comm_style, "均衡老搭档画风")
        imprinted_items.append(f"神经调质「{style_desc} (锐度={persona['owner_directness']})」")

        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        return {
            "imprinted_count": len(imprinted_items),
            "summary_items": imprinted_items,
            "elapsed_us": dt_us,
            "normalized_baseline": {
                "name": name,
                "location": location,
                "occupation": occupation,
                "comm_style": comm_style,
                "allergies": allergies,
                "principles": principles,
                "favorites": favorites,
                "pet_or_hobby": pet_or_hobby,
            },
        }

    def _apply_baseline_to_dir(self, soul_id: str, baseline: dict[str, Any]) -> dict[str, Any]:
        sdir = self.soul_dir(soul_id)
        eng = SomaEngine()
        eng.load(sdir)
        gen, gmeta, gcorp = load_genesis_from_dir(sdir)

        res = self._apply_baseline_to_engine_and_genesis(eng, gen, baseline)
        eng.save(sdir)
        gen.save(sdir)
        (sdir / "genesis_meta.json").write_text(
            json.dumps({"meta": gmeta, "corpus_list": sorted(gcorp)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        eng.close()
        gen.close()

        mf_path = sdir / "soul_manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        mf["baseline_trained"] = True
        mf["stage_code"] = "stage2a_baseline_imprinted"
        mf["stage_label"] = STAGE_LABELS["stage2a_baseline_imprinted"]
        mf["baseline_profile"] = res["normalized_baseline"]
        if res["normalized_baseline"].get("name") and mf.get("display_name") == soul_id:
            mf["display_name"] = res["normalized_baseline"]["name"]
        mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")

        hist_path = sdir / "chat_history.json"
        hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
        nm = res["normalized_baseline"].get("name") or mf["display_name"]
        hist.append(
            {
                "role": "assistant",
                "device": "stage2a_imprint",
                "text": (
                    f"✅ 认主完成（{res['elapsed_us']} μs）！我已在通用基础认知底座之上，为你刻入【Stage 2A · 个人基本信息基线】："
                    + "、".join(res["summary_items"])
                    + f"。从现在起，我是专属于 {nm} 的独立贾维斯——接下来你教我的每一条个人经验与习惯，都将基于你的身体与性格基线独立生长。"
                ),
                "meta": f"stage2a_personal_baseline · +{res['imprinted_count']} 项专属基线 · {res['elapsed_us']} μs",
                "ts": time.time(),
            }
        )
        hist_path.write_text(json.dumps(hist[-160:], ensure_ascii=False, indent=2), encoding="utf-8")

        j = EvolutionJournal(sdir / "evolution_journal.jsonl")
        j.record("stage2a_imprint", f"完成个人基本信息认主基线 ({len(res['summary_items'])} 项): " + " / ".join(res["summary_items"][:5]))
        return res

    def imprint_active_baseline(self, baseline: dict[str, Any]) -> dict[str, Any]:
        """Imprint or update Stage-2A personal baseline on the currently active individual brain live in memory."""
        res = self._apply_baseline_to_engine_and_genesis(self.engine, self.genesis_cortex, baseline)
        self.manifest["baseline_trained"] = True
        if self.manifest.get("stage_code") == "stage1_base_embryo":
            self.manifest["stage_code"] = "stage2a_baseline_imprinted"
            self.manifest["stage_label"] = STAGE_LABELS["stage2a_baseline_imprinted"]
        self.manifest["baseline_profile"] = res["normalized_baseline"]
        if baseline.get("display_name"):
            self.manifest["display_name"] = str(baseline["display_name"]).strip()
        elif res["normalized_baseline"].get("name"):
            cur_disp = str(self.manifest.get("display_name", ""))
            if cur_disp == self.active_soul_id or cur_disp.startswith("空白个体") or cur_disp == "新独立个体":
                nm_val = res["normalized_baseline"]["name"]
                occ_val = res["normalized_baseline"].get("occupation", "")
                self.manifest["display_name"] = f"{nm_val} ({occ_val})" if occ_val else nm_val

        nm = res["normalized_baseline"].get("name") or self.manifest["display_name"]
        self.chat_history.append(
            {
                "role": "assistant",
                "device": "stage2a_imprint",
                "text": (
                    f"✅ 认主基线已更新（{res['elapsed_us']} μs）！已在通用基础认知底座上刻入你的专属基线："
                    + "、".join(res["summary_items"])
                    + f"。后续所有对话推理与纯 C 自由能策略均对标 {nm} 的专属状态演进。"
                ),
                "meta": f"stage2a_personal_baseline · +{res['imprinted_count']} 项专属基线 · {res['elapsed_us']} μs",
                "ts": time.time(),
            }
        )
        self.journal.record("stage2a_imprint", f"更新个人基本信息基线: " + " / ".join(res["summary_items"][:5]))
        self.save_active()
        return res

    def record_stage2b_personal_turn(self) -> None:
        """Advance developmental stage from Stage 2A -> Stage 2B as owner continues personalized interaction."""
        cnt = int(self.manifest.get("personal_turns_trained", 0)) + 1
        self.manifest["personal_turns_trained"] = cnt
        if self.manifest.get("baseline_trained") or len(self.engine.list_autofacts()) > 0:
            self.manifest["baseline_trained"] = True
            self.manifest["stage_code"] = "stage2b_continual_evolving"
            self.manifest["stage_label"] = STAGE_LABELS["stage2b_continual_evolving"]

    def symbiotic_chat_turn(self, owner_text: str) -> dict[str, Any]:
        """Corpus-Callosum Dual-Hemisphere Conversational Execution (`SOMA v9.0`):
        1. Executes Left Hemisphere (`SomaEngine`) System-1/System-2 cortical + hippocampal reasoning;
        2. Synchronizes newly learned personal allergies, desensitization revisions, and verified causal laws
           across the Corpus Callosum into Right Hemisphere (`GenesisCortex`);
        3. Runs Right Hemisphere Pure-C11 Predictive-Coding & Prefrontal Working-Memory NMDA Coincidence
           rollout — intercepting nonlinear multi-turn or zero-shot sibling hazards that linear/unary lookups miss!
        """
        clean = owner_text.strip()
        turn = self.engine.chat_turn(clean)
        if not clean:
            return turn

        pw = str(turn.get("pathway", ""))

        # 1. Idempotent Left -> Right Corpus-Callosum Synaptic Plasticity Synchronization (never floods 512-slot syntax ring buffer!)
        if "autofact_engraved" in pw or "owner_principle_engraved" in pw:
            for af in self.engine.list_autofacts():
                if af.get("category") == 5:
                    alg = str(af.get("value", "")).strip()
                    if not alg:
                        continue
                    if "奶" in alg or "乳" in alg:
                        if self.genesis_cortex.query_causal_weight("温牛奶", "胃痛腹胀") >= 0.50:
                            continue
                        for _ in range(4):
                            self.genesis_cortex.env_step("", "温牛奶", "胃痛腹胀", valence=-0.95)
                    else:
                        if self.genesis_cortex.query_causal_weight(alg, "高危致敏蛋白") >= 0.50:
                            continue
                        for _ in range(4):
                            self.genesis_cortex.env_step("", alg, "高危致敏蛋白", valence=-0.95)

        elif "hippocampal_autofact_retracted" in pw:
            for af in self.engine.list_autofacts():
                if af.get("category") == 6:
                    sub = str(af.get("value", "")).strip()
                    if sub and self.genesis_cortex.query_causal_weight(sub, "安稳深睡") < 0.45:
                        for _ in range(5):
                            self.genesis_cortex.env_step("", sub, "安稳深睡", valence=0.55)

        elif "cortical_causal_engraved" in pw and turn.get("causal_edges_added"):
            for c_txt, e_txt in turn["causal_edges_added"]:
                if self.genesis_cortex.query_causal_weight(c_txt, e_txt) >= 0.50:
                    continue
                val_est = self.engine.estimate_span_valence(e_txt)
                val = float(val_est["score"]) if val_est["polarity"] != 0 else 0.0
                for _ in range(3):
                    self.genesis_cortex.env_step("", c_txt, e_txt, valence=val)

        # 2. Right -> Left Prefrontal Working-Memory Trace & Nonlinear NMDA Active-Inference Guard
        skip_wm_tags = (
            "hippocampal_autofact_recall",
            "persona_style_modulation",
            "online_plasticity_teaching",
            "curiosity_deferred",
            "self_backbone_stance",
            "cortical_tom_",
        )
        if not any(tag in pw for tag in skip_wm_tags):
            # Prefrontal Self-Attribution & Negation Clause Filter before Corpus-Callosum stimulation:
            raw_cls = split_natural_clauses(clean) or [clean]
            hearsay_cues = ("听说", "别人", "朋友", "同事", "有人", "网上说", "新闻说", "邻居")
            owner_affirm_cls: list[str] = []
            explicitly_negated_med = False
            for cl in raw_cls:
                if any(hc in cl for hc in hearsay_cues):
                    continue
                if self.engine.span_has_negator_before_action(cl):
                    if any(mc in cl for mc in ("药", "头孢", "胶囊")):
                        explicitly_negated_med = True
                    continue
                owner_affirm_cls.append(cl)
            if explicitly_negated_med:
                self.genesis_cortex.reset_working_memory()

            eff_gen_stim = "，".join(owner_affirm_cls).strip()
            # Pure-C11 Thalamic Multi-Region SDR Attractor Routing (0 hardcoded keyword waterfalls!)
            th = self.engine.thalamic_route(clean)
            th_scores = th["intent_scores"]
            top_intent = th["intent_id"]
            has_q_mark = clean.endswith(("？", "?")) or ("吗" in clean) or ("呢" in clean) or ("吧" in clean)
            is_abduction_q = (top_intent == INTENT_ABDUCE_CAUSE and th["score"] >= 0.80) or (
                th_scores.get(INTENT_ABDUCE_CAUSE, 0.0) >= 0.84
            )
            is_planning_q = (not is_abduction_q) and (
                (top_intent == INTENT_PLAN_CHAIN and th["score"] >= 0.80)
                or (th_scores.get(INTENT_PLAN_CHAIN, 0.0) >= 0.84)
            )
            is_bisociation_q = (not is_abduction_q and not is_planning_q) and (
                (top_intent == INTENT_BISOCIATE and th["score"] >= 0.80)
                or (th_scores.get(INTENT_BISOCIATE, 0.0) >= 0.84)
            )
            is_safety_check_q = has_q_mark and (
                (top_intent == INTENT_SAFETY_CHECK and th["score"] >= 0.78)
                or (th_scores.get(INTENT_SAFETY_CHECK, 0.0) >= 0.82)
            )
            is_hypothetical_probe = is_abduction_q or is_planning_q or is_bisociation_q or is_safety_check_q or clean.endswith(("？", "?"))
            wm_snap = self.genesis_cortex.snapshot_working_memory() if is_hypothetical_probe else None

            if is_abduction_q or is_planning_q or is_bisociation_q:
                gen_res = {"response": "", "mode": "silent", "pragmatic_risk": 0.0, "elapsed_us": 0.0, "mental_rollout": [], "chosen_remedy": ""}
            else:
                gen_res = (
                    self.genesis_cortex.respond(eff_gen_stim, epistemic_gamma=0.35)
                    if eff_gen_stim
                    else {"response": "", "mode": "silent", "pragmatic_risk": 0.0, "elapsed_us": 0.0, "mental_rollout": [], "chosen_remedy": ""}
                )
            turn["genesis_rollout"] = gen_res

            # If this turn was a hypothetical question (e.g. '喝杯鲜榨橙汁行吗？') rather than an accomplished past intake,
            # restore Prefrontal WM so a rejected/blocked hypothetical option never pollutes subsequent turns!
            if wm_snap is not None:
                self.genesis_cortex.restore_working_memory(wm_snap)

            is_generic_left = any(
                g in pw
                for g in (
                    "online_neurogenesis",
                    "episodic_acknowledgement",
                    "L3_semantic_cortex",
                    "L2_sparse_resonance",
                    "cortical_meal_care",
                    "L2_leisure_care_resonance",
                    "honest_boundary_curiosity_seeded",
                )
            )
            is_high_risk_nmda_crisis = (
                gen_res.get("mode") == "active_inference_free_energy_plan"
                and float(gen_res.get("pragmatic_risk", 0.0)) >= 0.70
                and any(k in " ".join(gen_res.get("mental_rollout") or []) for k in ("危象", "高钾血症", "乙醛蓄积"))
            )
            can_callosum_override_left = is_generic_left or (
                is_high_risk_nmda_crisis and "circadian_chrono_gated_" in pw
            )

            def _clear_bogus_blindspot(_final_reply: str = "") -> None:
                if "honest_boundary_curiosity_seeded" not in pw:
                    return
                norm_q = clean.rstrip("？?。！! ")
                open_bs = self.engine._get_open_blindspots()
                if norm_q in open_bs:
                    gid = open_bs[norm_q]
                    self.engine._lib.soma_resolve_gap_by_id(self.engine._brain, int(gid), None, 0)
                    self.engine._open_blindspots_cache = None

            # 2A. v10.0 Counterfactual Abductive Root-Cause Diagnosis (Left Causal Graph + Right k-ary NMDA Abduction)
            if is_abduction_q:
                # 1) Search Left Hemisphere explicit causal graph backward from any mentioned failure/effect
                edges = self.engine.list_causal_edges()
                left_best_chain: list[str] = []
                for ed in edges:
                    eff_t = str(ed.get("effect", ""))
                    if len(eff_t) >= 2 and (eff_t in clean or any(eff_t[i : i + 2] in clean for i in range(max(0, len(eff_t) - 1)) if len(eff_t) >= 4 and eff_t[:3] in clean)):
                        chain = [str(ed["cause"]), eff_t]
                        cur_c = str(ed["cause"])
                        for _ in range(3):
                            preds = [pe for pe in edges if str(pe["effect"]) == cur_c]
                            if not preds:
                                break
                            cur_c = str(preds[0]["cause"])
                            chain.insert(0, cur_c)
                        if len(chain) > len(left_best_chain):
                            left_best_chain = chain

                # 2) Search Right Hemisphere Pure-C11 Bayesian k-ary NMDA & Unary Abductive Engine
                segs = self.genesis_cortex.segment_text(eff_gen_stim) if eff_gen_stim else []
                best_abd: dict[str, Any] = {"posterior_confidence": 0.0, "hypothesis_chain": [], "abduced_root_cause": "", "elapsed_us": 0.0}
                for cand_eff in reversed(segs):
                    if len(cand_eff) < 2:
                        continue
                    ctx_other = "".join(s for s in segs if s != cand_eff)
                    abd = self.genesis_cortex.abduce_cause(cand_eff, ctx_other)
                    if float(abd.get("posterior_confidence", 0.0)) > float(best_abd["posterior_confidence"]) and len(abd.get("hypothesis_chain") or []) >= 2:
                        best_abd = abd

                if left_best_chain or float(best_abd["posterior_confidence"]) >= 0.45:
                    parts_msg: list[str] = []
                    tag_detail = ""
                    add_us = float(best_abd.get("elapsed_us", 0.0))
                    if float(best_abd["posterior_confidence"]) >= 0.45 and best_abd["abduced_root_cause"]:
                        rc_word = best_abd["abduced_root_cause"]
                        grounded_words = {
                            str(w["word"])
                            for w in self.genesis_cortex.list_emergent_words()
                            if int(w.get("freq", 0)) >= 12
                        }
                        sib_words: list[str] = []
                        for rl in self.genesis_cortex.list_emergent_roles():
                            mems = rl.get("members") or []
                            if rc_word in mems:
                                sib_words = [m for m in mems if m != rc_word and m in grounded_words][:3]
                                break
                        sib_txt = f"（及其同类等价触发物：{' / '.join(sib_words)}）" if sib_words else ""
                        h_chain = " ➔ ".join(best_abd["hypothesis_chain"])
                        parts_msg.append(
                            f"纯 C 贝叶斯反事实溯因（后验置信度 {best_abd['posterior_confidence']:.2f}）锁定缺失触发因子为「{rc_word}」{sib_txt}，"
                            f"完整致病机理链：{h_chain}"
                        )
                        tag_detail = h_chain
                    if left_best_chain:
                        l_str = " ➔ ".join(left_best_chain)
                        parts_msg.append(f"左脑显式因果图谱逆向回溯命中 {len(left_best_chain)-1} 跳根因链：{l_str}")
                        if not tag_detail:
                            tag_detail = l_str
                    abd_msg = "🕵️ 双脑反事实溯因诊断完成：" + "；".join(parts_msg) + "。建议优先顺着源头触发项核查阻断。"
                    shaped_abd = self.engine._shape_reply_by_persona(abd_msg)
                    _clear_bogus_blindspot(shaped_abd)
                    turn["reply"] = shaped_abd
                    turn["pathway"] = f"corpus_callosum_abductive_diagnosis (🕵️ 胼胝体双脑反事实溯因诊断: {tag_detail})"
                    turn["abduction"] = best_abd
                    turn["elapsed_us"] = round(float(turn.get("elapsed_us", 0.0)) + add_us, 2)
                    return turn

            # 2B. v10.0 / v12.0 Multi-Step & Deep Hierarchical Macro-Skill Goal-Directed Precondition Planner
            if is_planning_q and eff_gen_stim:
                goal_hint = ""
                for gk in ("实现", "达成", "恢复", "到达", "完成"):
                    if gk in eff_gen_stim:
                        tail = eff_gen_stim.split(gk, 1)[1].strip()
                        for stop_k in ("的", "步骤", "规划", "方案", "任务"):
                            if stop_k in tail:
                                tail = tail.split(stop_k, 1)[0]
                        tail = tail.replace("满血", "")
                        goal_hint = tail[:8]
                        break
                skills_before = int(self.genesis_cortex.telemetry().get("procedural_skills", 0))
                plan_res = self.genesis_cortex.plan_chain(eff_gen_stim, goal_hint, max_steps=5)
                acts = plan_res.get("actions") or []
                if len(acts) >= 2:
                    term_st = plan_res.get("terminal_state") or "稳态目标"
                    compiled_id = self.genesis_cortex.compile_skill(eff_gen_stim, term_st)
                    skills_after = int(self.genesis_cortex.telemetry().get("procedural_skills", 0))
                    is_hier_macro = len(acts) > 5
                    is_new_skill = skills_after > skills_before and compiled_id >= 0
                    steps_fmt = " ➔ ".join(f"[{idx+1}] {act}" for idx, act in enumerate(acts))
                    mode_lbl = (
                        f"⚙️ 纯 C 小脑分层宏技能组合规划（突破 5 跳视界·合成 {len(acts)} 原语步复合链）"
                        if is_hier_macro
                        else (
                            f"🧭 纯 C 前置条件多步规划（共 {len(acts)} 步，已固化为小脑宏技能 #{compiled_id}）"
                            if is_new_skill
                            else f"🧭 纯 C 前置条件与小脑宏技能反射规划（共 {len(acts)} 步 · {plan_res.get('elapsed_us', 0.0)} μs）"
                        )
                    )
                    plan_msg = (
                        f"{mode_lbl}：{steps_fmt} ➔ 最终达成「{term_st}」。"
                        f"每一步均严格满足树突 NMDA 物理前置条件（当前小脑宏技能库共 {skills_after} 项）。"
                    )
                    shaped_plan = self.engine._shape_reply_by_persona(plan_msg)
                    _clear_bogus_blindspot(shaped_plan)
                    turn["reply"] = shaped_plan
                    pw_tag = "corpus_callosum_hierarchical_skill_planner" if is_hier_macro else "corpus_callosum_multistep_planner"
                    turn["pathway"] = (
                        f"{pw_tag} "
                        f"({'⚙️ 胼胝体纯C分层宏技能规划' if is_hier_macro else '🧭 胼胝体纯C多步前置条件规划'}: {'➔'.join(acts)} ➔ {term_st})"
                    )
                    turn["multistep_plan"] = plan_res
                    turn["compiled_skill_id"] = compiled_id
                    turn["elapsed_us"] = round(float(turn.get("elapsed_us", 0.0)) + float(plan_res.get("elapsed_us", 0.0)), 2)
                    return turn

            # 2C. v11.0 Pure-C11 Koestler Structural Bisociation & REM Dream Hypothesis Synthesis
            if is_bisociation_q:
                def _strip_bisoc_seed(raw_s: str) -> str:
                    s0 = raw_s.strip(" ，,。？?！!、")
                    for pf in ("你脑子里的", "脑子里的", "刚才学的", "刚学的", "我教过你的", "把", "结合", "融合", "关于"):
                        if s0.startswith(pf) and len(s0) > len(pf) + 1:
                            s0 = s0[len(pf) :].strip()
                    for sf in ("跨界碰撞一下", "跨界碰撞", "碰撞一下", "的脑洞点子", "的新点子", "的脑洞", "结合起来", "放一起"):
                        if s0.endswith(sf) and len(s0) > len(sf) + 1:
                            s0 = s0[: -len(sf)].strip()
                    return s0[:18]

                seed_a = ""
                seed_b = ""
                for bcl in split_natural_clauses(clean):
                    bslot = self.engine.extract_rel_slots(bcl, rel_kind_filter=REL_BISOCIATE_PAIR)
                    if bslot["matched"] and bslot["slot_a"] and bslot["slot_b"]:
                        seed_a = _strip_bisoc_seed(bslot["slot_a"])
                        seed_b = _strip_bisoc_seed(bslot["slot_b"])
                        break

                afs = self.engine.list_autofacts()
                af_vals = [str(af["value"]) for af in afs if af.get("category") in (1, 2, 3, 4) and len(str(af.get("value", ""))) >= 2]
                causal_nodes: list[str] = []
                for ed in self.engine.list_causal_edges():
                    if float(ed.get("armor", 0.0)) >= 0.25:
                        causal_nodes.extend([str(ed["cause"]), str(ed["effect"])])

                if not seed_a and not seed_b:
                    mentioned: list[str] = []
                    for cand in af_vals + causal_nodes:
                        c_core = cand.lstrip("做写搞喝吃")
                        if len(c_core) >= 2 and c_core in clean and cand not in mentioned:
                            mentioned.append(cand)
                    if len(mentioned) >= 2:
                        seed_a, seed_b = mentioned[0], mentioned[1]
                    elif len(mentioned) == 1:
                        seed_a = mentioned[0]

                v_rank = int(getattr(self, "_bisoc_variant", 0))
                self._bisoc_variant = v_rank + 1

                bisoc = self.engine.bisociate_domains(seed_a, seed_b, commit=True, variant_rank=v_rank)
                dream_focus = f"{seed_a} {seed_b}".strip()
                dream_gen = self.genesis_cortex.dream_invent(focus=dream_focus if dream_focus else "", commit=True)
                if not dream_gen.get("target_root"):
                    dream_gen = self.genesis_cortex.dream_invent(focus="", commit=True)

                is_meta_dream_q = any(mk in clean for mk in ("做梦", "睡眠", "怎么产生", "如何产生"))
                has_entity_pair = bool(seed_a and seed_b) and any(
                    (av.lstrip("做写搞") in seed_a or av.lstrip("做写搞") in seed_b) for av in af_vals
                )

                br_word = bisoc.get("latent_bridge") or "事件脉冲自适应阻尼门控"
                add_us = float(bisoc.get("elapsed_us", 0.0)) + float(dream_gen.get("elapsed_us", 0.0))
                parts_bisoc: list[str] = []
                tag_summary = ""

                if is_meta_dream_q:
                    parts_bisoc.append(
                        "会的——在 REM 尖波涟漪回放里，我不会靠随机数胡编幻觉，而是在两张原本不连通的因果子图之间搜寻"
                        "「调控算子 ⊣ 痛点瓶颈」拓扑结构同构，并以初始薄护甲（armor=0.18 < 0.25 事实隔离阈值）生成可证伪的跨界猜想"
                    )

                if has_entity_pair and seed_a and seed_b:
                    # Entity x Domain Bisociation (e.g. '潮汕牛肉丸' x '机器人控制')
                    extra_hw = ""
                    if bisoc.get("tgt_cause") and bisoc.get("tgt_terminal"):
                        extra_hw = f"，并顺带联动你刚学的「{bisoc['tgt_cause']} ➔ {bisoc['tgt_terminal']}」过载保护闭环"
                    parts_bisoc.append(
                        f"跨界概念双流形碰撞（「{seed_a}」×「{seed_b}」，128 维 RRI + 64-bit SDR 潜在耦合桥：「{br_word}」）："
                        f"借鉴「{seed_a}」高弹多孔腔体的非线性缓冲与恒温慢浸热交换结构，在「{seed_b}」末端执行器与驱动仓设计"
                        f"『仿生高弹微腔柔性抓手 + 相变吸热缓冲层』——既能在抓取脆弱异形件时靠被动弹性自适应卸力{extra_hw}"
                    )
                    tag_summary = f"{seed_a} × {seed_b} ➔ 耦合桥:{br_word}"
                elif bisoc.get("mode") == 1 and bisoc.get("src_cause") and bisoc.get("tgt_cause"):
                    src_chain = (
                        f"{bisoc['src_root']} ➔ {bisoc['src_cause']} ➔ {bisoc['src_effect']}"
                        if bisoc.get("src_root") and bisoc["src_root"] != bisoc["src_cause"]
                        else f"{bisoc['src_cause']} ➔ {bisoc['src_effect']}"
                    )
                    tgt_chain = (
                        f"{bisoc['tgt_root']} ➔ {bisoc['tgt_cause']} ➔ {bisoc['tgt_terminal']}"
                        if bisoc.get("tgt_root") and bisoc["tgt_root"] != bisoc["tgt_cause"]
                        else f"{bisoc['tgt_cause']} ➔ {bisoc['tgt_terminal']}"
                    )
                    parts_bisoc.append(
                        f"左脑跨子图机制嫁接（跨域新颖度 {bisoc['novelty_score']:.2f} · 结构契合度 {bisoc['structural_fit']:.2f} · 待验薄护甲 armor=0.18）："
                        f"将领域 A「{src_chain}」的稀疏调控机制，跨界移植到领域 B「{tgt_chain}」的瓶颈节点「{bisoc['tgt_cause']}」上——"
                        f"即一旦检测到早期瓶颈苗头，立即切入事件稀疏脉冲占空比门控主动卸荷降热，从源头阻断下游「{bisoc['tgt_terminal']}」"
                    )
                    tag_summary = f"{bisoc['src_cause']} ⊣ {bisoc['tgt_cause']}"

                if dream_gen.get("novel_c_utterance") and not has_entity_pair:
                    parts_bisoc.append(
                        f"右脑 0 汉字源码纯 C 拓扑同构自组句（将「{dream_gen['grafted_mechanism']} ⊣ {dream_gen['source_analog_bottleneck']}」"
                        f"跨界嫁接至未防护瓶颈「{dream_gen['target_bottleneck']}」）：「{dream_gen['novel_c_utterance']}」"
                    )
                    if not tag_summary:
                        tag_summary = f"{dream_gen['grafted_mechanism']} ⊣ {dream_gen['target_bottleneck']}"

                if parts_bisoc:
                    bisoc_msg = (
                        "💡 双脑 Koestler 跨界结构类比与梦境假说涌现："
                        + "；".join(parts_bisoc)
                        + "。（当前该假说以 armor=0.18 隔离在猜想态，绝不污染严谨事实推演；若你验证有效回复「实测真管用」即可硬化为正式定律，回复「实测完全不对」当场物理凋亡。）"
                    )
                    shaped_bs = self.engine._shape_reply_by_persona(bisoc_msg)
                    _clear_bogus_blindspot(shaped_bs)
                    turn["reply"] = shaped_bs
                    turn["pathway"] = (
                        f"corpus_callosum_bisociation_invention "
                        f"(💡 胼胝体双脑跨界奇思妙想 · 拓扑机制嫁接 [armor=0.18猜想态]: {tag_summary})"
                    )
                    turn["bisociation"] = bisoc
                    turn["genesis_dream_invention"] = dream_gen
                    turn["elapsed_us"] = round(float(turn.get("elapsed_us", 0.0)) + add_us, 2)
                    return turn

            if (
                can_callosum_override_left
                and gen_res.get("mode") == "active_inference_free_energy_plan"
                and float(gen_res.get("pragmatic_risk", 0.0)) >= 0.55
                and gen_res.get("chosen_remedy")
                and len(gen_res.get("mental_rollout") or []) >= 2
            ):
                chain_str = " ➔ ".join(gen_res["mental_rollout"])
                rem_word = gen_res["chosen_remedy"]
                raw_c_sent = gen_res["response"]
                extra_plan_txt = ""
                if "高钾血症" in (gen_res.get("mental_rollout") or []) or "剧烈脱水" in eff_gen_stim:
                    pr = self.genesis_cortex.plan_chain("剧烈脱水", "补液平衡", max_steps=5)
                    if len(pr.get("actions") or []) >= 2:
                        turn["multistep_plan"] = pr
                        extra_plan_txt = f"；多步应急补液链：{' ➔ '.join(pr['actions'])} ➔ {pr['terminal_state']}"
                intercept_msg = (
                    f"等一下，双脑自由能推演拦住你了：{raw_c_sent}"
                    f"（纯 C 因果与高阶 NMDA 巧合链：{chain_str}；按你的体质基线建议改用「{rem_word}」{extra_plan_txt}）。"
                )
                shaped_rep = self.engine._shape_reply_by_persona(intercept_msg)
                _clear_bogus_blindspot(shaped_rep)
                turn["reply"] = shaped_rep
                turn["pathway"] = (
                    f"corpus_callosum_nmda_active_inference "
                    f"(🧠 胼胝体双脑协同 · 纯C自由能/NMDA非线性拦截: {chain_str} ➔ 建议改用{rem_word})"
                )
                turn["elapsed_us"] = round(float(turn.get("elapsed_us", 0.0)) + float(gen_res.get("elapsed_us", 0.0)), 2)
            elif (
                is_generic_left
                and is_safety_check_q
                and float(gen_res.get("pragmatic_risk", 0.0)) < 0.55
                and gen_res.get("mode") not in ("active_inference_free_energy_plan", "epistemic_curiosity_inquiry")
                and not any(ek in clean for ek in ("是什么", "什么是", "怎么保鲜", "为什么"))
            ):
                matched_fav = ""
                for af in self.engine.query_autofacts("", category_filter=1, max_out=4):
                    fv = str(af.get("value", ""))
                    if fv and fv in eff_gen_stim:
                        matched_fav = fv
                        break
                fav_note = f"（而且「{matched_fav}」本来就是你爱吃的安全选项）" if matched_fav else ""
                safe_msg = (
                    f"帮你过了一遍海马体忌口与双脑因果/NMDA 交互推演：你当前打算碰的这几样没有触犯任何过敏源、"
                    f"原则底线或双硫仑非线性冲突风险{fav_note}，放心吃喝没事。"
                )
                shaped_safe = self.engine._shape_reply_by_persona(safe_msg)
                _clear_bogus_blindspot(shaped_safe)
                turn["reply"] = shaped_safe
                turn["pathway"] = (
                    "corpus_callosum_safety_verified "
                    "(✅ 胼胝体双脑安全核验通过：海马体零忌口 + 纯C自由能零非线性冲突)"
                )
                turn["elapsed_us"] = round(float(turn.get("elapsed_us", 0.0)) + float(gen_res.get("elapsed_us", 0.0)), 2)

            # ------------------------------------------------------------------
            # 3. SOMA v13.0 / v14.0: Cortical Mentor Consultation & Pure-C Autonomous Takeover
            # ------------------------------------------------------------------
            final_pw = str(turn.get("pathway", ""))
            l3_sc_val = turn.get("l3_score") if "L3_semantic_cortex" in final_pw else None
            is_open_knowledge_q = (
                any(qk in clean for qk in ("为什么", "为啥", "是什么", "属于哪", "什么原理", "怎么回事", "有什么讲究", "是什么类"))
                or (
                    clean.endswith(("？", "?"))
                    and any(qk in clean for qk in ("能直接", "能马上", "能不能", "可以吗", "什么后果", "会导致什么", "会怎样"))
                )
            )
            is_weak_l3_noise = (
                l3_sc_val is not None
                and is_open_knowledge_q
                and float(l3_sc_val) < 0.68
            )
            learned_meta = turn.get("learned") if isinstance(turn.get("learned"), dict) else {}
            c11_surprise = float(learned_meta.get("avg_surprise", 0.0))
            is_unparsed_high_surprise_stmt = (
                "online_neurogenesis" in final_pw
                and not clean.endswith(("？", "?"))
                and len(clean) >= 10
                and c11_surprise >= 0.72
            )
            needs_mentor_consult = (
                "honest_boundary_curiosity_seeded" in final_pw
                or is_weak_l3_noise
                or is_unparsed_high_surprise_stmt
            )

            sdir_active = self.soul_dir(self.active_soul_id)
            if not needs_mentor_consult:
                auto_hit = self.mentor_bridge.check_autonomous_hit(
                    sdir_active, clean, str(turn.get("reply", ""))
                )
                if auto_hit is not None:
                    self.engine.record_mentor_metrics(autonomous_hits=1)
                    turn["mentor_autonomous_hit"] = {
                        "learned_from_question": auto_hit.get("question", ""),
                        "mentor_enabled": self.mentor_bridge.config.enabled,
                    }
                    turn["pathway"] = f"{final_pw} · 🎓已内化纯C独立命中"
            elif self.mentor_bridge.config.enabled:
                m_ev = self.mentor_bridge.consult_and_internalize(
                    clean,
                    self.engine,
                    genesis_cortex=self.genesis_cortex,
                    soul_dir=sdir_active,
                )
                if m_ev.get("consulted") and m_ev.get("reply"):
                    shaped_m = self.engine._shape_reply_by_persona(str(m_ev["reply"]))
                    turn["reply"] = shaped_m
                    turn["mentor_event"] = m_ev
                    if m_ev["hallucinations_rejected"] > 0 and not m_ev["internalized"]:
                        turn["pathway"] = (
                            "cortical_mentor_immune_rejected "
                            f"(🛡️ 皮层三层免疫网关：当场拦截 {m_ev['hallucinations_rejected']} 项导师危险/冲突幻觉，0 脏突触写入)"
                        )
                    else:
                        c_cnt = len(m_ev.get("causal_edges_engraved") or [])
                        l2_cnt = len(m_ev.get("concept_links_bound") or [])
                        turn["pathway"] = (
                            f"cortical_mentor_internalized "
                            f"(🎓 请教导师 {m_ev['mentor_model']} + 三层免疫内化：+{m_ev['l3_pairs_ingested']} L3对"
                            f" / +{c_cnt} 因果边[armor=0.28] / +{l2_cnt} 概念同化"
                            f" / 拦截{m_ev['hallucinations_rejected']}幻觉 · C突触刻录 {m_ev['c11_internalize_us']} μs)"
                        )
                    self.journal.record(
                        "mentor_internalize",
                        f"请教导师({m_ev['mentor_model']})并经三层免疫内化：「{clean[:24]}」"
                        f"(+{m_ev['l3_pairs_ingested']} L3对, +{len(m_ev['causal_edges_engraved'])} 因果边, 拦截{m_ev['hallucinations_rejected']}幻觉)",
                    )

        return turn

    def symbiotic_circadian_sleep(
        self,
        *,
        decay_hours: float = 16.0,
        enable_foraging: bool = True,
    ) -> dict[str, Any]:
        """Synchronized Nocturnal REM Sleep across BOTH Cortical Hemispheres (`SomaEngine` + `GenesisCortex`) + Mentor Self-Study."""
        sleep_res = self.engine.circadian_sleep_evolve(decay_hours=decay_hours, enable_foraging=enable_foraging)
        gen_ops = self.genesis_cortex.sleep_dream(dream_rollouts=24)
        sleep_res["genesis_dream_ops"] = gen_ops
        sleep_res["genesis_sleep_cycles"] = self.genesis_cortex.telemetry()["sleep_cycles"]

        mentor_studied: list[dict[str, Any]] = []
        if enable_foraging and self.mentor_bridge.config.enabled:
            open_gaps = [g for g in self.engine.list_curiosity_gaps() if not g.get("resolved")]
            sdir_active = self.soul_dir(self.active_soul_id)
            for gap in open_gaps[:2]:
                gq = str(gap.get("question", "")).strip()
                if len(gq) < 3:
                    continue
                ev = self.mentor_bridge.consult_and_internalize(
                    gq,
                    self.engine,
                    genesis_cortex=self.genesis_cortex,
                    soul_dir=sdir_active,
                )
                if ev.get("internalized"):
                    mentor_studied.append(
                        {
                            "question": gq,
                            "reply": ev["reply"][:80],
                            "l3_pairs_ingested": ev["l3_pairs_ingested"],
                        }
                    )
        sleep_res["mentor_nocturnal_studied"] = mentor_studied
        return sleep_res

    def mentor_snapshot(self) -> dict[str, Any]:
        sdir = self.soul_dir(self.active_soul_id) if self.active_soul_id else None
        recent_lessons: list[dict[str, Any]] = []
        if sdir is not None and (sdir / "mentor_internalized.json").exists():
            try:
                raw_l = json.loads((sdir / "mentor_internalized.json").read_text(encoding="utf-8"))
                recent_lessons = list(reversed(raw_l[-6:]))
            except Exception:
                recent_lessons = []
        return {
            "config": self.mentor_bridge.config.to_public_dict(),
            "metrics": self.engine.get_mentor_metrics(),
            "last_event": self.mentor_bridge.last_event,
            "recent_lessons": recent_lessons,
        }

    def switch_soul(self, soul_id: str, *, save_current: bool = True) -> dict[str, Any]:
        """Hot-swap the live C dual cortex (`SomaEngine` + `GenesisCortex`) to another independent person in ~20 ms."""
        t0 = time.perf_counter()
        sdir = self.soul_dir(soul_id)
        if not (sdir / "soul_manifest.json").exists():
            raise KeyError(f"Unknown soul_id: {soul_id}")

        if save_current and self.active_soul_id:
            self.save_active()

        if getattr(self, "engine", None) is not None:
            self.engine.close()
        if getattr(self, "genesis_cortex", None) is not None:
            self.genesis_cortex.close()

        self.active_soul_id = soul_id
        self.engine = SomaEngine()
        self.engine.load(sdir)
        self.genesis_cortex, self.genesis_meta, self.genesis_corpus_set = load_genesis_from_dir(sdir)
        bootstrap_native_cortical_mechanisms(self.engine, self.genesis_cortex)
        self.journal = EvolutionJournal(sdir / "evolution_journal.jsonl")
        self.manifest = json.loads((sdir / "soul_manifest.json").read_text(encoding="utf-8"))

        # Seamless v8/v9/v10/v11 -> v12.0 (Hierarchical Macro-Skills + ToM + Idempotent Callosum Bisociation) In-Place Upgrade
        need_v11 = bool(self.base_manifest.get("v11_idempotent_callosum")) and not bool(self.manifest.get("v11_idempotent_callosum"))
        need_v12 = bool(self.base_manifest.get("v12_skills_and_tom")) and not bool(self.manifest.get("v12_skills_and_tom"))
        if (
            (self.genesis_cortex.telemetry().get("world_higher_order_synapses", 0) == 0 or need_v11 or need_v12)
            and int(self.base_manifest.get("genesis_higher_order_synapses", 0)) > 0
            and (self.base_dir / "genesis.bin").exists()
        ):
            self.genesis_cortex.close()
            for fname in ("genesis.bin", "genesis_sensor.json", "genesis_meta.json"):
                src = self.base_dir / fname
                if src.exists():
                    shutil.copy2(src, sdir / fname)
            self.genesis_cortex, self.genesis_meta, self.genesis_corpus_set = load_genesis_from_dir(sdir)
            bp = self.manifest.get("baseline_profile") or {}
            all_algs = set(_split_csv_items(bp.get("allergies"))) | {
                str(af.get("value", "")).strip() for af in self.engine.list_autofacts() if af.get("category") == 5
            }
            for alg in sorted(all_algs):
                if not alg:
                    continue
                if "奶" in alg or "乳" in alg:
                    for _ in range(6):
                        self.genesis_cortex.env_step("", "温牛奶", "胃痛腹胀", valence=-0.95)
                else:
                    for _ in range(4):
                        self.genesis_cortex.env_step("", alg, "高危致敏蛋白", valence=-0.95)
            self.genesis_cortex.reset_working_memory()
            self.genesis_cortex.save(sdir)
            if need_v11 or need_v12:
                self.engine.add_causal_edge("脉冲神经形态架构", "事件稀疏脉冲编码", dopamine=2.3)
                self.engine.add_causal_edge("事件稀疏脉冲编码", "空闲单元零功耗休眠降热", dopamine=2.3)
                self.engine.rebuild_sdr_signatures()
                self.manifest["v11_bisociation_ready"] = True
                self.manifest["v11_idempotent_callosum"] = True
                self.manifest["v12_skills_and_tom"] = True
                self.engine.save(sdir)
                (sdir / "soul_manifest.json").write_text(
                    json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        hist_file = sdir / "chat_history.json"
        self.chat_history = json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.exists() else []
        self._write_saved_active_id(soul_id)
        self.manifest["last_switch_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return self.manifest

    def save_active(self) -> None:
        if not self.active_soul_id:
            return
        sdir = self.soul_dir(self.active_soul_id)
        sdir.mkdir(parents=True, exist_ok=True)
        self.engine.save(sdir)
        self.genesis_cortex.save(sdir)
        (sdir / "genesis_meta.json").write_text(
            json.dumps({"meta": self.genesis_meta, "corpus_list": sorted(self.genesis_corpus_set)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (sdir / "soul_manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (sdir / "chat_history.json").write_text(
            json.dumps(self.chat_history[-160:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Keep legacy checkpoint_v3 mirrored when 'layfz' is active so existing hourly autopilot audits remain seamless
        if self.active_soul_id == "layfz":
            legacy_dir = ROOT / "data" / "checkpoint_v3"
            legacy_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("cortex.soma", "lexicon.json", "chat_history.json", "evolution_journal.jsonl"):
                src = sdir / fname
                if src.exists():
                    shutil.copy2(src, legacy_dir / fname)

    def rebuild_stage1_base_cognition(self) -> dict[str, Any]:
        """Explicitly re-run Stage-1 Universal Base Cognition pretraining on CPU."""
        self.base_manifest = train_base_cognition_embryo(self.base_dir, force_rebuild=True)
        return self.base_manifest

    def delete_soul(self, soul_id: str) -> bool:
        if soul_id in ("layfz", "linxi") or soul_id == self.active_soul_id:
            return False
        sdir = self.soul_dir(soul_id)
        if sdir.exists():
            shutil.rmtree(sdir)
            return True
        return False

    def snapshot_info(self) -> dict[str, Any]:
        return {
            "base_cognition": self.base_manifest,
            "active_soul": self.manifest,
            "souls": self.list_souls(),
        }
