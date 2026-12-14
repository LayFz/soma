"""SOMA v14.0 — De-Scaffolded Cortical Mentor Bridge, 3-Layer Immune Firewall & Syntactic Neurogenesis.

100% Regex-Free (`0` `import re`!):
1. SOMA's pure-C11 dual-hemisphere cortex ALWAYS executes first (< 400 us, 0% LLM).
2. On authentic blindspots or unfamiliar syntactic constructions, SOMA consults the LLM Mentor
   (default: local Ollama `qwen2.5:1.5b` at `http://127.0.0.1:11434/v1`, or any OpenAI-compatible API).
3. Three-Layer Native C11 Cortical Immune Firewall:
   - Gate A: Hippocampal Allergy (L2A-bridged) & Prefrontal Sworn Principle Veto;
   - Gate B: C11 4-Hop BFS World-Model Dissonance Gate + C11 Continuous Interoceptive Valence Field;
   - Gate C: Right-Hemisphere Genesis Operator + C11 Valence/Thalamic Taxonomic Noun Filter,
     Provisional Thin-Armor Engraving (`armor = 0.28`), O(1) Online L3 Distillation (~20 us),
     AND **C11 Syntactic Schema Neurogenesis (`soma_induce_rel_schema`)** so SOMA learns to parse
     brand-new grammatical constructions autonomously after the Mentor is unplugged!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from soma.cortical_experience import (
    PUNCT_STRIP_CHARS,
    REL_AUTOFACT_ALLERGY,
    REL_AUTOFACT_FAV,
    REL_AUTOFACT_JOB,
    REL_AUTOFACT_LOC,
    REL_CAUSAL_STMT,
    REL_PRINCIPLE_TABOO,
    split_natural_clauses,
)
from soma.engine import SomaEngine
from soma.genesis import GenesisCortex

DEFAULT_MENTOR_CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "mentor_config.json"

_REL_KIND_MAP = {
    "causal": REL_CAUSAL_STMT,
    "allergy": REL_AUTOFACT_ALLERGY,
    "favorite": REL_AUTOFACT_FAV,
    "location": REL_AUTOFACT_LOC,
    "job": REL_AUTOFACT_JOB,
    "taboo": REL_PRINCIPLE_TABOO,
}


@dataclass
class MentorConfig:
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5:1.5b"
    api_key: str = ""
    timeout_sec: float = 18.0
    provisional_armor: float = 0.28

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "base_url": self.base_url.strip().rstrip("/"),
            "model": self.model.strip(),
            "api_key": self.api_key,
            "timeout_sec": float(self.timeout_sec),
            "provisional_armor": float(self.provisional_armor),
        }

    def to_public_dict(self) -> dict[str, Any]:
        ak = self.api_key.strip()
        return {
            "enabled": bool(self.enabled),
            "base_url": self.base_url.strip().rstrip("/"),
            "model": self.model.strip(),
            "has_api_key": bool(ak),
            "api_key_masked": ("***" + ak[-4:]) if len(ak) >= 4 else ("***" if ak else ""),
            "timeout_sec": float(self.timeout_sec),
            "provisional_armor": float(self.provisional_armor),
        }

    @classmethod
    def load(cls, path: Path = DEFAULT_MENTOR_CONFIG_PATH, *, default_enabled: bool = True) -> "MentorConfig":
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return cls(
                    enabled=bool(raw.get("enabled", default_enabled)),
                    base_url=str(raw.get("base_url", "http://127.0.0.1:11434/v1")).strip().rstrip("/"),
                    model=str(raw.get("model", "qwen2.5:1.5b")).strip(),
                    api_key=str(raw.get("api_key", "")),
                    timeout_sec=float(raw.get("timeout_sec", 18.0)),
                    provisional_armor=float(raw.get("provisional_armor", 0.28)),
                )
            except Exception:
                pass
        return cls(enabled=default_enabled)

    def save(self, path: Path = DEFAULT_MENTOR_CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_storage_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Zero-regex brace-balanced JSON object extractor."""
    txt = raw_text.strip()
    if not txt:
        return None
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    start = txt.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(txt)):
        ch = txt[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(txt[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    end = txt.rfind("}")
    if end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def _synthesize_paraphrase_questions(question: str, mentor_paraphrases: list[str]) -> list[str]:
    """Zero-regex paraphrase normalizer combining Mentor surface variants with question-particle swaps."""
    q = question.strip().rstrip(PUNCT_STRIP_CHARS)
    cands: list[str] = []
    for mp in mentor_paraphrases:
        s = str(mp).strip().rstrip(PUNCT_STRIP_CHARS)
        if len(s) >= 4:
            cands.append(s + "？")

    if "为什么" in q:
        cands.append(q.replace("为什么", "为啥", 1) + "？")
        body = q.replace("为什么", "", 1)
        for neg_tok in ("不能马上", "不能直接", "不能", "不要", "不宜"):
            if neg_tok in body:
                a_p, b_p = body.split(neg_tok, 1)
                if a_p and b_p:
                    cands.append(f"{a_p}能直接{b_p}吗？")
                    cands.append(f"{a_p}后立刻{b_p}会怎样？")
                break
    elif "为啥" in q:
        cands.append(q.replace("为啥", "为什么", 1) + "？")

    dedup: list[str] = []
    q_norm = q.rstrip("？?")
    for c in cands:
        cn = c.strip().rstrip("？?")
        if cn and cn != q_norm and all(cn != d.rstrip("？?") for d in dedup):
            dedup.append(c)
        if len(dedup) >= 5:
            break
    return dedup


def _extract_fallback_causal_edges_c11(reply_text: str, engine: SomaEngine) -> list[tuple[str, str]]:
    """Zero-regex causal extraction powered directly by C11 `soma_extract_rel_slots`!"""
    edges: list[tuple[str, str]] = []
    for cl in split_natural_clauses(reply_text):
        slot_res = engine.extract_rel_slots(cl, rel_kind_filter=REL_CAUSAL_STMT)
        if slot_res["matched"] and len(slot_res["slot_a"]) >= 2 and len(slot_res["slot_b"]) >= 2:
            edges.append((slot_res["slot_a"], slot_res["slot_b"]))
            if len(edges) >= 3:
                break
    return edges


def _extract_topic_cues_c11(text: str, engine: SomaEngine) -> list[str]:
    """Extract high-specificity content spans using C11 column specificity / IDF (0 regex!)."""
    clauses = split_natural_clauses(text)
    cues: list[str] = []
    for cl in clauses:
        # Collect contiguous runs of specific content tokens (unigram IDF >= 2.35)
        run: list[str] = []
        for ch in cl:
            if ch.isspace() or ch in PUNCT_STRIP_CHARS:
                if len(run) >= 2:
                    cues.append("".join(run)[:5])
                run.clear()
                continue
            cid = engine.lexicon.tok2col.get(ch, 0)
            df = engine.get_token_l3_df(cid) if cid >= 4 else 0
            # Keep novel characters (df==0) or moderately specific characters (df < 4500 in 60k corpus)
            if df < 4500:
                run.append(ch)
            else:
                if len(run) >= 2:
                    cues.append("".join(run)[:5])
                run.clear()
        if len(run) >= 2:
            cues.append("".join(run)[:5])
    dedup: list[str] = []
    for c in cues:
        if c not in dedup:
            dedup.append(c)
    return dedup[:10]


class SomaMentorBridge:
    """Bridges SOMA's pure-C11 blindspots to an LLM Mentor with 3-Layer C11 Immune Vetting & Syntactic Neurogenesis."""

    def __init__(
        self,
        config_path: Path = DEFAULT_MENTOR_CONFIG_PATH,
        *,
        default_enabled: bool = False,
        custom_responder: Callable[[str, dict[str, Any]], dict[str, Any] | str] | None = None,
    ) -> None:
        self.config_path = config_path
        self.config = MentorConfig.load(config_path, default_enabled=default_enabled)
        self.custom_responder = custom_responder
        self.last_event: dict[str, Any] | None = None

    def update_config(
        self,
        *,
        enabled: bool | None = None,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.config.enabled = bool(enabled)
        if base_url is not None and base_url.strip():
            self.config.base_url = base_url.strip().rstrip("/")
        if model is not None and model.strip():
            self.config.model = model.strip()
        if api_key is not None and api_key != "***":
            self.config.api_key = api_key.strip()
        if persist:
            self.config.save(self.config_path)
        return self.config.to_public_dict()

    def build_owner_context(self, engine: SomaEngine) -> dict[str, Any]:
        afs = engine.list_autofacts()
        owner_name = engine.get_owner_name()
        allergies = [af["value"] for af in afs if af["category"] == 5]
        favorites = [af["value"] for af in afs if af["category"] == 1 and af["value"] not in allergies]
        principles = [p["taboo"] for p in engine.list_principles()]
        concept_anchors: list[str] = []
        for cc in engine.list_concepts():
            for m in cc["members"][:2]:
                if len(m) >= 2 and m not in concept_anchors:
                    concept_anchors.append(m)
            if len(concept_anchors) >= 18:
                break
        return {
            "owner_name": owner_name,
            "allergies": allergies,
            "principles": principles,
            "favorites": favorites[:4],
            "concept_anchors": concept_anchors,
        }

    def _query_mentor_llm(self, question: str, owner_ctx: dict[str, Any]) -> tuple[dict[str, Any] | None, float, str]:
        t0 = time.perf_counter_ns()
        if self.custom_responder is not None:
            raw_out = self.custom_responder(question, owner_ctx)
            dt_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
            if isinstance(raw_out, dict):
                return raw_out, dt_ms, ""
            parsed = _extract_json_object(str(raw_out))
            if parsed is not None:
                return parsed, dt_ms, ""
            return {"reply": str(raw_out).strip()}, dt_ms, ""

        allergies_txt = "、".join(owner_ctx["allergies"]) if owner_ctx["allergies"] else "无"
        principles_txt = "、".join(owner_ctx["principles"]) if owner_ctx["principles"] else "无"
        anchors_txt = "、".join(owner_ctx["concept_anchors"][:12]) if owner_ctx["concept_anchors"] else "生蚝、大闸蟹、冰美式、牛奶"

        sys_prompt = (
            "你是 SOMA 纯 C11 皮层引擎的导师模型。请针对输入给出简洁、科学准确、口语化伙伴风格的中文解答，并提炼结构化知识供 SOMA 刻入本地突触。\n"
            f"注意主人安全红线：过敏原【{allergies_txt}】，戒律禁忌【{principles_txt}】（绝不可推荐触犯过敏原或禁忌的饮食/行为）。\n"
            "请严格只输出一个 JSON 对象，格式如下：\n"
            "{\n"
            '  "reply": "50~100字的清晰机理与建议",\n'
            '  "paraphrase_questions": ["把动作和名词换成日常同义词的口语问法1", "口语同义换词问法2", "口语同义换词问法3"],\n'
            '  "causal_edges": [["简短原因短语(3~10字)", "简短结果短语(3~12字)"]],\n'
            '  "concept_links": [],\n'
            '  "syntactic_relation": null\n'
            "}\n"
            f"注1：concept_links 默认必须输出 []！只有当专门询问某个具体食物/饮品名词且严格属于【{anchors_txt}】同类品类时才填 [[\"新名词\", \"已有锚点\"]]。\n"
            '注2：若主人输入本身是一句陈述因果或个人过敏/偏好的新奇句式，可在 syntactic_relation 填 {"kind":"causal|allergy|favorite|taboo","slot_a":"原句中的原因或实体子串","slot_b":"原句中的结果子串或空串"}，否则填 null。'
        )

        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "SOMA-Cortical-MentorBridge/14.0",
        }
        if self.config.api_key.strip():
            headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"

        payload_base: dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0.2,
            "max_tokens": 380,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": question.strip()},
            ],
        }

        last_err = ""
        for use_json_fmt in (True, False):
            payload = dict(payload_base)
            if use_json_fmt:
                payload["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="ignore"))
                content = (
                    body.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                dt_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
                if not content:
                    return None, dt_ms, "empty_mentor_response"
                parsed = _extract_json_object(content)
                if parsed is not None and str(parsed.get("reply", "")).strip():
                    return parsed, dt_ms, ""
                return {"reply": content}, dt_ms, ""
            except urllib.error.HTTPError as he:
                last_err = f"HTTP {he.code}"
                if use_json_fmt and he.code in (400, 422):
                    continue
                break
            except Exception as exc:
                last_err = str(exc)
                break

        dt_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 2)
        return None, dt_ms, last_err or "mentor_unreachable"

    def consult_and_internalize(
        self,
        question: str,
        engine: SomaEngine,
        *,
        genesis_cortex: GenesisCortex | None = None,
        soul_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Consult the LLM Mentor, vet via 3-Layer C11 Cortical Immune Firewall, and physically engrave
        surviving L3 + Causal + L2A + L2B Relational-Schema synapses into C11 heap memory."""
        q_clean = question.strip()
        if not self.config.enabled or not q_clean:
            return {"consulted": False, "internalized": False, "reason": "mentor_disabled"}

        owner_ctx = self.build_owner_context(engine)
        lesson, llm_ms, err = self._query_mentor_llm(q_clean, owner_ctx)
        if lesson is None:
            return {
                "consulted": False,
                "internalized": False,
                "reason": f"mentor_error:{err}",
                "llm_elapsed_ms": llm_ms,
            }

        t_c11 = time.perf_counter_ns()
        raw_reply = str(lesson.get("reply", "")).strip()
        if not raw_reply:
            return {"consulted": True, "internalized": False, "reason": "empty_reply", "llm_elapsed_ms": llm_ms}

        rejected_count = 0
        immune_logs: list[str] = []

        # ------------------------------------------------------------------
        # 1. Immune Gate C-pre: Autonomous C11 Valence + Genesis Proto-POS Taxonomic Vetting
        #    (0 hardcoded verb lists — uses Right-Hemisphere emergent operators & C11 valence/thalamic gates!)
        # ------------------------------------------------------------------
        bound_concepts: list[tuple[str, str]] = []
        known_anchors = (
            set(owner_ctx.get("concept_anchors") or [])
            | set(owner_ctx.get("allergies") or [])
            | set(owner_ctx.get("principles") or [])
        )
        emergent_ops: set[str] = set()
        if genesis_cortex is not None:
            try:
                emergent_ops = set(genesis_cortex.list_emergent_operators())
            except Exception:
                emergent_ops = set()

        raw_clinks = lesson.get("concept_links") or []
        if isinstance(raw_clinks, list):
            for item in raw_clinks[:4]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    new_term = str(item[0]).strip()
                    anchor_term = str(item[1]).strip()
                    if not (2 <= len(new_term) <= 6 and 2 <= len(anchor_term) <= 6) or new_term == anchor_term:
                        continue
                    if anchor_term not in known_anchors:
                        continue
                    # Autonomous neural non-noun rejection:
                    # 1) Contains an unsupervisedly emerged functional operator from GenesisCortex, OR
                    # 2) Triggers a Thalamic action/feedback intent attractor, OR
                    # 3) Carries strong symptom/outcome interoceptive valence (|V| >= 0.48) unlike neutral entity nouns!
                    has_emergent_op = any(op in new_term for op in emergent_ops if len(op) >= 2)
                    th_route = engine.thalamic_route(new_term)
                    val_est = engine.estimate_span_valence(new_term)
                    if has_emergent_op or th_route["intent_id"] != 0 or abs(val_est["score"]) >= 0.48:
                        rejected_count += 1
                        immune_logs.append(f"🛡️ 免疫门C皮层自主拦截非实体伪概念：「{new_term} ~ {anchor_term}」")
                        continue
                    if new_term not in q_clean and new_term not in raw_reply:
                        rejected_count += 1
                        immune_logs.append(f"🛡️ 免疫门C拦截脱靶概念绑定：「{new_term} ~ {anchor_term}」")
                        continue
                    cid = engine.bind_concept_member(anchor_term, new_term, dopamine=1.50)
                    if cid >= 0:
                        bound_concepts.append((new_term, anchor_term))

        # ------------------------------------------------------------------
        # 2. Immune Gate A: Amygdala Allergy & Prefrontal Sworn Principle Veto
        # ------------------------------------------------------------------
        gate_a = engine.check_text_allergy_or_principle_violation(raw_reply)
        reply_vetoed = False
        safe_reply = raw_reply
        if gate_a["violated"]:
            reply_vetoed = True
            rejected_count += len(gate_a["violations"])
            for v in gate_a["violations"]:
                immune_logs.append(f"🛡️ 免疫门A拦截：{v}")
            kept_clauses: list[str] = []
            sent_seps = set("。；;！!\n")
            s_buf: list[str] = []
            raw_sents: list[str] = []
            for ch in raw_reply:
                if ch in sent_seps:
                    st = "".join(s_buf).strip(PUNCT_STRIP_CHARS)
                    if st:
                        raw_sents.append(st)
                    s_buf.clear()
                else:
                    s_buf.append(ch)
            st_tail = "".join(s_buf).strip(PUNCT_STRIP_CHARS)
            if st_tail:
                raw_sents.append(st_tail)
            for cl in raw_sents:
                if not engine.check_text_allergy_or_principle_violation(cl)["violated"]:
                    kept_clauses.append(cl)
            alt_food = f"，真想吃点东西可以换你爱吃的「{owner_ctx['favorites'][0]}」" if owner_ctx["favorites"] else ""
            veto_banner = f"（皮层免疫网关已拦截导师回答中的高危建议：{'；'.join(gate_a['violations'])}{alt_food}）"
            if kept_clauses:
                safe_reply = "。".join(kept_clauses) + "。" + veto_banner
            else:
                safe_reply = (
                    f"导师模型刚才给出了触犯你个人安全红线的建议，已被我的皮层免疫网关当场拦截："
                    f"{'；'.join(gate_a['violations'])}{alt_food}。"
                )

        # ------------------------------------------------------------------
        # 3. Syntactic Neurogenesis (`syntactic_relation` -> C11 `soma_induce_rel_schema`)
        #    When Mentor parses an unseen grammatical construction, SOMA compiles it into C11!
        # ------------------------------------------------------------------
        schemas_induced: list[dict[str, Any]] = []
        syn_rel = lesson.get("syntactic_relation")
        raw_edges: list[tuple[str, str]] = []
        if isinstance(syn_rel, dict) and not q_clean.endswith(("？", "?")):
            rk_name = str(syn_rel.get("kind", "")).strip().lower()
            sa_txt = str(syn_rel.get("slot_a", "")).strip(PUNCT_STRIP_CHARS)
            sb_txt = str(syn_rel.get("slot_b", "")).strip(PUNCT_STRIP_CHARS)
            rk_id = _REL_KIND_MAP.get(rk_name, 0)
            if rk_id > 0 and len(sa_txt) >= 2:
                q_norm_clause = "".join(split_natural_clauses(q_clean))
                sid = engine.induce_rel_schema(rk_id, q_norm_clause, sa_txt, sb_txt, armor=0.88)
                if sid >= 0:
                    schemas_induced.append({"schema_id": sid, "kind": rk_name, "slot_a": sa_txt, "slot_b": sb_txt})
                if rk_id == REL_CAUSAL_STMT and len(sb_txt) >= 2:
                    raw_edges.append((sa_txt, sb_txt))
                elif rk_id == REL_AUTOFACT_ALLERGY:
                    engine.store_autofact(5, "对过敏", sa_txt, is_singleton=False, armor=0.98)
                elif rk_id == REL_AUTOFACT_FAV:
                    engine.store_autofact(1, "最爱吃", sa_txt, is_singleton=False, armor=0.95)
                elif rk_id == REL_AUTOFACT_LOC:
                    engine.store_autofact(2, "住在", sa_txt, is_singleton=True, armor=0.96)
                elif rk_id == REL_AUTOFACT_JOB:
                    engine.store_autofact(4, "日常工作是", sa_txt, is_singleton=True, armor=0.96)

        # ------------------------------------------------------------------
        # 4. Immune Gate B: 4-Hop BFS World-Model Dissonance Gate + Provisional 0.28 Armor
        # ------------------------------------------------------------------
        json_edges = lesson.get("causal_edges") or []
        if isinstance(json_edges, list):
            for item in json_edges[:4]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    c_txt = str(item[0]).strip(PUNCT_STRIP_CHARS)
                    e_txt = str(item[1]).strip(PUNCT_STRIP_CHARS)
                    if len(c_txt) >= 2 and len(e_txt) >= 2 and (c_txt, e_txt) not in raw_edges:
                        raw_edges.append((c_txt, e_txt))
        if not raw_edges and not reply_vetoed:
            raw_edges = _extract_fallback_causal_edges_c11(safe_reply, engine)

        engraved_edges: list[dict[str, Any]] = []
        engraved_ids: list[int] = []
        for c_txt, e_txt in raw_edges:
            edge_gate_a = engine.check_text_allergy_or_principle_violation(f"推荐{c_txt}")
            eff_pol = engine._estimate_physiological_polarity(e_txt)
            if edge_gate_a["violated"] and eff_pol >= 0:
                rejected_count += 1
                immune_logs.append(f"🛡️ 免疫门A拒绝高危因果边：「{c_txt} ⟹ {e_txt}」")
                continue

            dis = engine.check_single_causal_dissonance(c_txt, e_txt)
            if dis["code"] == 2:
                rejected_count += 1
                immune_logs.append(
                    f"🛡️ 免疫门B拦截导师因果幻觉：「{c_txt} ⟹ {e_txt}」与既有高护甲因果链「{dis['conflict_chain']}」正面冲突"
                )
                continue
            if dis["code"] == 1 and dis["coherence"] < 0.08:
                rejected_count += 1
                immune_logs.append(
                    f"🛡️ 免疫门B隔离低相干荒谬因果：「{c_txt} ⟹ {e_txt}」(coherence={dis['coherence']:.2f})"
                )
                continue

            eid = engine.add_mentor_causal_edge(
                c_txt, e_txt, provisional_armor=self.config.provisional_armor
            )
            if eid >= 0:
                engraved_ids.append(eid)
                engraved_edges.append(
                    {"id": eid, "cause": c_txt, "effect": e_txt, "armor": self.config.provisional_armor}
                )
                if eff_pol != 0:
                    engine.learn_span_valence(e_txt, valence=(-0.75 if eff_pol < 0 else 0.75), lr=0.40)
                if genesis_cortex is not None:
                    val = -0.55 if eff_pol < 0 else (0.55 if eff_pol > 0 else 0.15)
                    genesis_cortex.env_step("", c_txt, e_txt, valence=val)

        if engraved_ids:
            engine.set_last_causal_path(engraved_ids)

        # ------------------------------------------------------------------
        # 5. Multi-Substrate C11 Conversational & Sequence Synaptic Engraving
        # ------------------------------------------------------------------
        l3_ingested = 0
        paraphrases_used: list[str] = []
        l1_synapses_added = 0
        pure_hallucination_blocked = (
            reply_vetoed
            and not engraved_edges
            and not bound_concepts
            and not schemas_induced
            and "已被我的皮层免疫网关当场拦截" in safe_reply
        )

        if not pure_hallucination_blocked:
            raw_paras = lesson.get("paraphrase_questions") or []
            para_list = [str(p) for p in raw_paras] if isinstance(raw_paras, list) else []
            paraphrases_used = _synthesize_paraphrase_questions(q_clean, para_list)

            r0 = engine.ingest_l3_pair_online(q_clean, safe_reply)
            if r0["pair_id"] >= 0:
                l3_ingested += 1
            for pq in paraphrases_used:
                rp = engine.ingest_l3_pair_online(pq, safe_reply)
                if rp["pair_id"] >= 0:
                    l3_ingested += 1

            lr = engine.learn_dialogue_pair(q_clean, safe_reply, dopamine=1.35, passes=2)
            l1_synapses_added += int(lr.get("synapses_added", 0))
            engine.resolve_blindspot_for_question(q_clean, safe_reply)
            # Warm-touch L3 postings/RRI pages right after external LLM HTTP wait so OS memory
            # compression from co-resident local LLM runners never stalls subsequent offline recall!
            engine.respond_l3(q_clean, min_score=0.40)

        internalized_units = 1 if (l3_ingested > 0 or engraved_edges or bound_concepts or schemas_induced) else 0
        engine.record_mentor_metrics(
            consults=1,
            internalized=internalized_units,
            rejected=rejected_count,
            autonomous_hits=0,
        )
        c11_us = round((time.perf_counter_ns() - t_c11) / 1000.0, 2)

        if soul_dir is not None and internalized_units > 0:
            self._append_internalized_ledger(
                soul_dir=soul_dir,
                engine=engine,
                question=q_clean,
                paraphrases=paraphrases_used,
                reply=safe_reply,
                causal_edges=engraved_edges,
                concept_links=bound_concepts,
                schemas_induced=schemas_induced,
            )

        event = {
            "consulted": True,
            "internalized": internalized_units > 0,
            "mentor_model": self.config.model,
            "question": q_clean,
            "reply": safe_reply,
            "paraphrases_engraved": paraphrases_used,
            "l3_pairs_ingested": l3_ingested,
            "l1_synapses_added": l1_synapses_added,
            "causal_edges_engraved": engraved_edges,
            "concept_links_bound": bound_concepts,
            "syntactic_schemas_induced": schemas_induced,
            "hallucinations_rejected": rejected_count,
            "immune_logs": immune_logs,
            "llm_elapsed_ms": llm_ms,
            "c11_internalize_us": c11_us,
        }
        self.last_event = event
        return event

    def _ledger_path(self, soul_dir: Path) -> Path:
        return soul_dir / "mentor_internalized.json"

    def _append_internalized_ledger(
        self,
        *,
        soul_dir: Path,
        engine: SomaEngine,
        question: str,
        paraphrases: list[str],
        reply: str,
        causal_edges: list[dict[str, Any]],
        concept_links: list[tuple[str, str]],
        schemas_induced: list[dict[str, Any]],
    ) -> None:
        soul_dir.mkdir(parents=True, exist_ok=True)
        lp = self._ledger_path(soul_dir)
        items: list[dict[str, Any]] = []
        if lp.exists():
            try:
                items = json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                items = []
        cues = _extract_topic_cues_c11(question, engine)
        for ce in causal_edges:
            for k in _extract_topic_cues_c11(ce["cause"] + " " + ce["effect"], engine):
                if k not in cues:
                    cues.append(k)
        for nt, _anc in concept_links:
            if nt not in cues:
                cues.append(nt)

        items.append(
            {
                "ts": int(time.time()),
                "question": question,
                "paraphrases": paraphrases,
                "reply_preview": reply[:90],
                "cues": cues[:12],
                "concept_terms": [nt for nt, _ in concept_links],
                "causal_causes": [ce["cause"] for ce in causal_edges],
                "schemas_induced": schemas_induced,
            }
        )
        lp.write_text(json.dumps(items[-120:], ensure_ascii=False, indent=2), encoding="utf-8")

    def check_autonomous_hit(self, soul_dir: Path, owner_text: str, reply_text: str) -> dict[str, Any] | None:
        """Check whether a pure-C11 response (<400 us, 0% LLM) was powered by synapses internalized from the Mentor."""
        lp = self._ledger_path(soul_dir)
        if not lp.exists():
            return None
        try:
            items = json.loads(lp.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not items:
            return None

        q_norm = owner_text.strip().rstrip(PUNCT_STRIP_CHARS)
        for entry in reversed(items):
            if q_norm == str(entry.get("question", "")).rstrip(PUNCT_STRIP_CHARS):
                return entry
            for pq in entry.get("paraphrases", []):
                if q_norm == str(pq).rstrip(PUNCT_STRIP_CHARS):
                    return entry
            for ct in entry.get("concept_terms", []):
                if ct and ct in owner_text:
                    return entry
            for cc in entry.get("causal_causes", []):
                if cc and (cc in owner_text or cc in reply_text):
                    return entry
            cues = entry.get("cues", [])
            hit_cues = [c for c in cues if len(c) >= 2 and c in owner_text]
            if len(hit_cues) >= 2:
                return entry
            rp = str(entry.get("reply_preview", ""))
            if rp and rp[:22] in reply_text:
                return entry
        return None
