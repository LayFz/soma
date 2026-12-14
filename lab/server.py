"""SOMA-Symbiosis v14.0 De-Scaffolded Pure-C11 Cortical Daemon (Thalamic SDR Router, Leaky Valence & Syntactic Neurogenesis).

100% Sovereign Pure C11 Dual Neural Kernel (`libsoma.dylib` / `libsoma.so`):
  - Stage 1: Owner-neutral Universal Base Cognition Embryo (`data/base_cognition_v8/`, 60,620 dialogues + physical/physiological laws)
  - Stage 2: Physically isolated per-person Jarvis souls (`data/souls/<soul_id>/`) with Stage-2A baseline imprinting & Stage-2B continual plasticity
  - v13.0 Cortical Mentor Bridge: On authentic blindspots, consults a local/OpenAI-compatible Mentor (`qwen2.5:1.5b`), vets via 3-Layer C11 Immune Firewall, and internalizes directly into C11 L3/Causal/L2A synapses for <400 us Mentor-OFF recall.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.base_cognition import load_genesis_from_dir
from soma.pulse import MacPulseProbe
from soma.soul_profiles import SoulProfileManager

HTML_PATH = Path(__file__).resolve().parent / "index.html"


def get_lan_ip() -> str:
    try:
        for iface in ("en0", "en1"):
            proc = subprocess.run(
                ["ipconfig", "getifaddr", iface],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            ip = proc.stdout.strip()
            if ip and not ip.startswith("198.18."):
                return ip
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("223.5.5.5", 80))
            ip = str(s.getsockname()[0])
            if not ip.startswith("198.18."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


soul_mgr = SoulProfileManager(enable_mentor=True)
pulse_probe = MacPulseProbe()
brain_lock = threading.Lock()


def genesis_snapshot() -> dict[str, Any]:
    gc = soul_mgr.genesis_cortex
    tel = gc.telemetry()
    return {
        "telemetry": tel,
        "meta": soul_mgr.genesis_meta,
        "emergent_words": [w["word"] for w in gc.list_emergent_words()[:18]],
        "emergent_operators": gc.list_emergent_operators(),
        "emergent_roles": gc.list_emergent_roles()[:6],
        "procedural_skills": gc.list_procedural_skills(),
    }


def full_state() -> dict[str, Any]:
    pulse = pulse_probe.sample()
    return {
        "lan_url": f"http://{get_lan_ip()}:8766",
        "pulse": pulse.__dict__,
        "souls": soul_mgr.snapshot_info(),
        "mentor": soul_mgr.mentor_snapshot(),
        "stats": soul_mgr.engine.stats(),
        "genesis": genesis_snapshot(),
        "journal": soul_mgr.journal.recent(limit=10),
        "chat_history": soul_mgr.chat_history[-120:],
    }


class SymbiosisHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            raw = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path == "/assets/logo.png":
            logo_path = ROOT / "assets" / "logo.png"
            if logo_path.exists():
                raw = logo_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

        if self.path == "/api/state":
            with brain_lock:
                payload = full_state()
            self._send_json(payload)
            return

        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

        with brain_lock:
            self._handle_post_locked(body)

    def _handle_post_locked(self, body: dict[str, Any]) -> None:
        engine = soul_mgr.engine
        chat_history = soul_mgr.chat_history
        journal = soul_mgr.journal

        # --- Stage-1 & Stage-2 Multi-Person Individual Soul Endpoints ---
        if self.path == "/api/souls/switch":
            sid = str(body.get("soul_id", "")).strip()
            mf = soul_mgr.switch_soul(sid, save_current=True)
            self._send_json({"switched": mf, "state": full_state()})
            return

        if self.path == "/api/souls/fork":
            disp = str(body.get("display_name", "")).strip() or "新独立个体"
            sid = str(body.get("soul_id", "")).strip()
            baseline = body.get("baseline") if isinstance(body.get("baseline"), dict) else None
            mf = soul_mgr.fork_from_base_cognition(
                soul_id=sid,
                display_name=disp,
                baseline=baseline,
                activate=True,
            )
            self._send_json({"forked": mf, "state": full_state()})
            return

        if self.path == "/api/souls/imprint_baseline":
            res = soul_mgr.imprint_active_baseline(body)
            self._send_json({"imprinted": res, "state": full_state()})
            return

        if self.path == "/api/base_cognition/rebuild":
            bm = soul_mgr.rebuild_stage1_base_cognition()
            self._send_json({"base_cognition": bm, "state": full_state()})
            return

        if self.path == "/api/mentor/config":
            en = body.get("enabled") if "enabled" in body else None
            burl = body.get("base_url") if "base_url" in body else None
            mdl = body.get("model") if "model" in body else None
            akey = body.get("api_key") if "api_key" in body else None
            cfg = soul_mgr.mentor_bridge.update_config(
                enabled=bool(en) if en is not None else None,
                base_url=str(burl) if burl is not None else None,
                model=str(mdl) if mdl is not None else None,
                api_key=str(akey) if akey is not None else None,
                persist=True,
            )
            mode_txt = f"🟢 已接通导师 ({cfg['model']})" if cfg["enabled"] else "🔌 已拔掉导师（100% 纯 C11 断网独立模式）"
            journal.record("mentor_mode", mode_txt)
            self._send_json({"mentor": soul_mgr.mentor_snapshot(), "state": full_state()})
            return

        # --- Core Conversational & Cortical Dynamics Endpoints (Active Individual Soul) ---
        if self.path == "/api/chat":
            text = str(body.get("text", "")).strip()
            device = str(body.get("device", "mac_desktop"))
            if text:
                chat_history.append(
                    {"role": "user", "device": device, "text": text, "meta": device, "ts": time.time()}
                )
                turn = soul_mgr.symbiotic_chat_turn(text)
                pw = turn["pathway"]
                if "curiosity_seeded" in pw:
                    journal.record("blindspot", f"记录待求知盲区：「{text[:24]}」")
                elif "corpus_callosum_multistep_planner" in pw:
                    journal.record("planner", f"纯C多步前置条件规划：「{text[:24]}」")
                elif "corpus_callosum_bisociation" in pw:
                    journal.record("bisociation", f"双脑跨界奇思妙想假说：「{text[:24]}」")
                elif "corpus_callosum_abductive" in pw:
                    journal.record("abduction", f"双脑反事实溯因诊断：「{text[:24]}」")
                elif "corpus_callosum_nmda" in pw:
                    journal.record("corpus_callosum", f"胼胝体双脑协同拦截：「{text[:24]}」")
                elif "autofact_" in pw:
                    journal.record("hippocampus", f"海马体记忆演进：{pw.split('(', 1)[-1].rstrip(')')}")
                elif "curiosity_closed" in pw:
                    journal.record("curiosity_closed", f"主人亲授闭合盲区：{pw.split('：', 1)[-1].rstrip(')')}")
                chat_history.append(
                    {
                        "role": "assistant",
                        "device": "soma_c_brain",
                        "text": turn["reply"],
                        "meta": f"{turn['elapsed_us']} μs · {turn['pathway']}",
                        "ts": time.time(),
                    }
                )
                soul_mgr.record_stage2b_personal_turn()
                soul_mgr.save_active()
                self._send_json({"turn": turn, "state": full_state()})
                return
            self._send_json({"state": full_state()})
            return

        if self.path == "/api/query_raw":
            prompt = str(body.get("prompt", "")).strip()
            comp = engine.complete(prompt, max_tokens=48)
            self._send_json({"completion": comp, "state": full_state()})
            return

        if self.path == "/api/pulse_mode":
            mode = body.get("mode")
            pulse_probe.set_override(mode)
            self._send_json({"state": full_state()})
            return

        if self.path == "/api/stimulus":
            stim = str(body.get("stimulus", "")).strip()
            p = pulse_probe.sample()
            res = engine.subconscious_pulse(stim, inhibitory_current=p.inhibitory_current)
            if res["status"] == "spiked" and res["message"]:
                chat_history.append(
                    {
                        "role": "assistant",
                        "device": "proactive_spike",
                        "text": res["message"],
                        "meta": f"⚡ 潜意识突触点火 ({res['elapsed_us']} μs, V={res['voltage']})",
                        "ts": time.time(),
                    }
                )
            soul_mgr.save_active()
            self._send_json({"pulse_result": res, "state": full_state()})
            return

        if self.path == "/api/pacemaker_ff":
            minutes = float(body.get("minutes", 50.0))
            p = pulse_probe.sample()
            tick = engine.pacemaker_tick(
                dt_sec=minutes * 60.0, inhibitory_current=p.inhibitory_current
            )
            if tick["status"] == "spiked" and tick["message"]:
                chat_history.append(
                    {
                        "role": "assistant",
                        "device": "proactive_spike",
                        "text": tick["message"],
                        "meta": f"💧 内源节律突触自发点火 ({tick['elapsed_us']} μs, V={tick['voltage']})",
                        "ts": time.time(),
                    }
                )
            soul_mgr.save_active()
            self._send_json({"tick": tick, "state": full_state()})
            return

        if self.path == "/api/decay":
            hours = float(body.get("hours", 48.0))
            res = engine.metabolic_decay(hours=hours)
            soul_mgr.save_active()
            self._send_json({"decay": res, "state": full_state()})
            return

        if self.path == "/api/rem":
            res = engine.rem_sleep(rollouts=48, rollout_len=20)
            soul_mgr.save_active()
            self._send_json({"rem": res, "state": full_state()})
            return

        if self.path == "/api/circadian_sleep":
            decay_h = float(body.get("decay_hours", 16.0))
            sleep_res = soul_mgr.symbiotic_circadian_sleep(decay_hours=decay_h, enable_foraging=True)
            for ff in sleep_res.get("self_foraged_facts", []):
                journal.record("self_study", f"夜间自主查百科习得：「{ff['question']}」➔ {ff['definition'][:32]}")
                chat_history.append(
                    {
                        "role": "assistant",
                        "device": "curiosity_spike",
                        "text": (
                            f"刚在夜间睡眠整理突触时，我顺手自己去翻了百科把白天的盲区补上了：\n"
                            f"「{ff['question']}」➔ {ff['definition']}"
                        ),
                        "meta": "📚 夜间零大模型百科自习结业 (已自动刻入当前个体 L1 与 L3 皮层)",
                        "ts": time.time(),
                    }
                )
            st_now = engine.stats()
            journal.record(
                "circadian_sleep",
                (
                    f"第 {sleep_res['circadian_cycles']} 夜睡眠进化：free {sleep_res['pruned_synapses']} 弱突触 · "
                    f"L1➔L3 +{sleep_res['l3_reverse_distilled']} · 存活 {st_now['live_synapses']} 突触"
                ),
                {"ram_mb": st_now["total_cortex_ram_mb"], "healthy": st_now["health"]["healthy"]},
            )
            p = pulse_probe.sample()
            cur = engine.curiosity_tick(dt_sec=1.0, inhibitory_current=p.inhibitory_current)
            if cur["status"] == "spiked" and cur["message"]:
                chat_history.append(
                    {
                        "role": "assistant",
                        "device": "curiosity_spike",
                        "text": cur["message"],
                        "meta": (
                            f"🔭 睡眠觉醒 · 好奇心主动求知 (第 {sleep_res['circadian_cycles']} 夜进化 · "
                            f"free {sleep_res['pruned_synapses']} 弱突触 · L1➔L3 反向蒸馏 +{sleep_res['l3_reverse_distilled']})"
                        ),
                        "ts": time.time(),
                    }
                )
            soul_mgr.save_active()
            self._send_json({"circadian": sleep_res, "curiosity": cur, "state": full_state()})
            return

        if self.path == "/api/nearest_words":
            tok = str(body.get("token", "雨")).strip()
            q = tok[0] if tok else "雨"
            nbrs = engine.nearest_semantic_words(q, k=8)
            self._send_json({"token": q, "neighbors": nbrs})
            return

        if self.path == "/api/genesis/stimulate":
            gc = soul_mgr.genesis_cortex
            stim = str(body.get("stimulus") or body.get("text") or "").strip()
            seg = gc.segment_text(stim)
            res = gc.respond(stim, epistemic_gamma=0.45)
            resp = res.get("response", "")
            res["segmented_stimulus"] = seg
            res["novel_out_of_corpus"] = bool(resp) and (resp not in soul_mgr.genesis_corpus_set)
            self._send_json({"result": res, "genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/plan":
            gc = soul_mgr.genesis_cortex
            init_st = str(body.get("init_state", "")).strip()
            goal_st = str(body.get("goal_state", "")).strip()
            max_st = int(body.get("max_steps", 5))
            res = gc.plan_chain(init_st, goal_st, max_steps=max_st)
            self._send_json({"plan": res, "genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/compile_skill":
            gc = soul_mgr.genesis_cortex
            init_st = str(body.get("init_state", "")).strip()
            goal_st = str(body.get("goal_state", "")).strip()
            sid = gc.compile_skill(init_st, goal_st)
            soul_mgr.save_active()
            self._send_json({"skill_id": sid, "skills": gc.list_procedural_skills(), "genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/abduce":
            gc = soul_mgr.genesis_cortex
            eff = str(body.get("observed_effect", "")).strip()
            ctx = str(body.get("known_context", "")).strip()
            res = gc.abduce_cause(eff, ctx)
            self._send_json({"abduction": res, "genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/dream_invent":
            gc = soul_mgr.genesis_cortex
            foc = str(body.get("focus", "")).strip()
            res = gc.dream_invent(foc, commit=True)
            utt = res.get("novel_c_utterance", "")
            res["novel_out_of_corpus"] = bool(utt) and (utt not in soul_mgr.genesis_corpus_set)
            self._send_json({"invention": res, "genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/experience":
            gc = soul_mgr.genesis_cortex
            raw_txt = str(body.get("text", "")).strip()
            valence = float(body.get("valence", 0.0))
            if raw_txt:
                for _ in range(4):
                    gc.observe_raw_stream(raw_txt.replace("|", " "))
                gc.induce_morphology(min_freq=3, min_cohesion=2.3)
                for _ in range(3):
                    gc.experience_episode(raw_txt, valence=valence)
                gc.consolidate_syntax()
                soul_mgr.genesis_corpus_set.add(raw_txt.split("|")[-1])
                soul_mgr.genesis_corpus_set.add(raw_txt.replace("|", ""))
                soul_mgr.record_stage2b_personal_turn()
                soul_mgr.save_active()
            self._send_json({"genesis": genesis_snapshot()})
            return

        if self.path == "/api/genesis/shock":
            kind = str(body.get("kind", "lactose_shock"))
            if kind == "reset_wm":
                soul_mgr.genesis_cortex.reset_working_memory()
                note = "已清空当前个体的前额叶工作记忆痕迹 (WM=0)，跨轮次延迟巧合门控已归零。"
                self._send_json({"note": note, "genesis": genesis_snapshot()})
                return
            if kind == "reset":
                soul_mgr.genesis_cortex.close()
                soul_mgr.genesis_cortex, soul_mgr.genesis_meta, soul_mgr.genesis_corpus_set = load_genesis_from_dir(
                    soul_mgr.base_dir
                )
                # Re-apply current person's physiological allergies onto their reset Genesis cortex!
                bp = soul_mgr.manifest.get("baseline_profile") or {}
                for alg in (bp.get("allergies") or []):
                    if "奶" in alg or "乳" in alg:
                        for _ in range(6):
                            soul_mgr.genesis_cortex.env_step("", "温牛奶", "胃痛腹胀", valence=-0.95)
                note = "已从 Stage-1 基础认知底座重置当前个体的纯 C 涌现皮层（并保留当前个体的体质基线）"
            else:
                for _ in range(6):
                    soul_mgr.genesis_cortex.env_step("", "温牛奶", "胃痛腹胀", valence=-0.95)
                note = "已向当前个体注入环境突变冲击：温牛奶 ➔ 胃痛腹胀 (-0.95)，再次刺激「深夜手冲耶加」观察在线策略翻转！"
            soul_mgr.save_active()
            self._send_json({"note": note, "genesis": genesis_snapshot()})
            return

        if self.path == "/api/reset_nursery":
            cur_id = soul_mgr.active_soul_id
            disp = soul_mgr.manifest.get("display_name", cur_id)
            bp = soul_mgr.manifest.get("baseline_profile") or None
            mf = soul_mgr.fork_from_base_cognition(
                soul_id=cur_id,
                display_name=disp,
                baseline=bp,
                activate=True,
            )
            self._send_json({"nursery": mf, "state": full_state()})
            return

        self._send_json({"error": "unknown endpoint"}, status=404)


def background_pacemaker_loop() -> None:
    last_ts = time.time()
    last_auto_sleep_ts = last_ts
    while True:
        time.sleep(2.5)
        now = time.time()
        dt = min(6.0, max(0.5, now - last_ts))
        last_ts = now
        try:
            with brain_lock:
                engine = soul_mgr.engine
                journal = soul_mgr.journal
                chat_history = soul_mgr.chat_history
                p = pulse_probe.sample(now=now)
                if p.idle_seconds >= 7200.0 and (now - last_auto_sleep_ts) >= 43200.0:
                    slp_auto = soul_mgr.symbiotic_circadian_sleep(decay_hours=16.0, enable_foraging=True)
                    for ff in slp_auto.get("self_foraged_facts", []):
                        journal.record("self_study", f"深夜无人值守自习：「{ff['question']}」➔ {ff['definition'][:32]}")
                    journal.record(
                        "auto_circadian_sleep",
                        f"深夜闲置自动完成第 {slp_auto['circadian_cycles']} 夜睡眠进化 (free {slp_auto['pruned_synapses']} 弱突触)",
                    )
                    last_auto_sleep_ts = now
                    soul_mgr.save_active()

                tick = engine.pacemaker_tick(dt_sec=dt, inhibitory_current=p.inhibitory_current)
                if tick["status"] == "spiked" and tick["message"]:
                    chat_history.append(
                        {
                            "role": "assistant",
                            "device": "proactive_spike",
                            "text": tick["message"],
                            "meta": f"💧 内源节律突触自发点火 ({tick['elapsed_us']} μs, V={tick['voltage']})",
                            "ts": now,
                        }
                    )
                    soul_mgr.save_active()
                    continue

                cur = engine.curiosity_tick(dt_sec=dt, inhibitory_current=p.inhibitory_current)
                if cur["status"] == "spiked" and cur["message"]:
                    chat_history.append(
                        {
                            "role": "assistant",
                            "device": "curiosity_spike",
                            "text": cur["message"],
                            "meta": f"🔭 好奇心认知缺口主动求知 ({cur['elapsed_us']} μs)",
                            "ts": now,
                        }
                    )
                    soul_mgr.save_active()
        except Exception:
            pass


def main() -> None:
    t = threading.Thread(target=background_pacemaker_loop, daemon=True)
    t.start()
    port = 8766
    srv = ThreadingHTTPServer(("0.0.0.0", port), SymbiosisHandler)
    print(f"🧬 SOMA-Symbiosis v14.0 De-Scaffolded Cortical Daemon listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
