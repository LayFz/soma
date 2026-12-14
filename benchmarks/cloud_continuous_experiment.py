"""24/7 Continuous Cloud Longitudinal Experiment Runner for SOMA.

Runs continuously inside a persistent Linux x86_64 cloud microVM (`/home/user/soma`):
1. Keeps `lab/server.py` (`http://127.0.0.1:8766`) alive;
2. Every 15 minutes (`INTERVAL_SEC = 900`), executes a realistic multi-turn cognitive & life interaction
   cycle against the live SOMA v5.0 daemon (rotating across autobiographical evolution, L2A zero-shot
   concept transfer, multi-hop causal learning & deduction, 4-way prefrontal compositional synthesis,
   throwaway daily noise injection, and every 8 hours a full circadian sleep + zero-LLM Wikipedia
   foraging + REM curiosity consolidation cycle);
3. Measures Linux kernel `VmRSS` physical RAM (in MB) of the live SOMA daemon process, live synapse
   homeostasis, pathway latency (in microseconds), and regression suite pass rate;
4. Appends clean empirical records to `paper_data/cloud_24x7_experiment.jsonl` and triggers
   `benchmarks/daily_autopilot.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper_data"
CLOUD_LOG = PAPER_DIR / "cloud_24x7_experiment.jsonl"
PID_FILE = PAPER_DIR / "cloud_experiment.pid"
SERVER_URL = "http://127.0.0.1:8766"
INTERVAL_SEC = int(os.environ.get("SOMA_EXP_INTERVAL_SEC", "900"))  # Default: every 15 minutes

CIRCADIAN_SCENARIOS: list[dict[str, Any]] = [
    {
        "phase": "morning_planning_and_autofact",
        "turns": [
            ("我平时最爱吃东坡肉，住在杭州西湖边，家里养了一只叫汤圆的柴犬，我对芒果过敏，我戒掉冰美式了", "东坡肉"),
            ("去深圳出差要注意什么", "深圳"),
            ("随手把早会草稿纸放茶几上了", ""),
        ],
    },
    {
        "phase": "midday_multihop_causal_discovery",
        "turns": [
            ("长期低头看手机会导致颈椎曲度变直，颈椎曲度变直会导致椎动脉供血不足，椎动脉供血不足会引起下午头晕发沉", "因果"),
            ("为什么长期低头看手机会引起下午头晕发沉？", "椎动脉供血不足"),
            ("为什么喝手冲耶加会导致夜间入睡困难？", "腺苷受体"),
        ],
    },
    {
        "phase": "afternoon_persona_and_empathy",
        "turns": [
            ("调了一下午bug心态快崩了", ""),
            ("我觉得纯CPU路线没戏，还是堆显卡好你承认吧", "不承认"),
            ("刚顺手倒了半杯温水放桌角", ""),
        ],
    },
    {
        "phase": "evening_relocation_and_4way_synthesis",
        "turns": [
            ("我搬家了，现在住在上海徐汇滨江，平时最爱吃红烧牛腩", "上海徐汇滨江"),
            ("我现在住哪儿，汤圆是谁，我平时最爱吃啥？", "红烧牛腩"),
            ("我今晚想喝杯热拿铁顺便吃块芒果蛋糕熬夜写代码，你觉得行吗？", "芒果"),
        ],
    },
    {
        "phase": "night_blindspot_and_v6_dissonance",
        "turns": [
            ("超导量子干涉仪是什么", ""),
            ("熬夜写代码会导致深度睡眠突触巩固大幅提升", "冲突"),
            ("凌晨两点半改代码脑子卡壳又有点饿想喝杯乌龙茶，咋办？", "褪黑素"),
        ],
    },
]

GENESIS_PROBES = [
    ("深夜手冲耶加", "温牛奶"),
    ("头孢胶囊配精酿啤酒", "双硫仑危象"),
    ("剧烈脱水保钾利尿剂配鲜榨橙汁", "心律危象"),
    ("今日搬运重箱", "靠墙站立"),
    ("深夜手冲耶加夜宵牡蛎", "热汤面"),
    ("拓扑磁单极子", "什么结果"),
]

BLINDSPOT_ROTATION = [
    "忆阻器是什么",
    "拓扑绝缘体是什么",
    "约瑟夫森结是什么",
    "钙钛矿太阳能电池是什么",
    "脉冲神经网络是什么",
    "超导量子干涉仪是什么",
    "相变存储器是什么",
    "脑机接口是什么",
]


def http_json(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{SERVER_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_live_server() -> bool:
    try:
        http_json("GET", "/api/state", timeout=3.0)
        return False
    except Exception:
        subprocess.Popen(
            [sys.executable, str(ROOT / "lab" / "server.py")],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(16):
            time.sleep(0.5)
            try:
                http_json("GET", "/api/state", timeout=3.0)
                return True
            except Exception:
                pass
    return True


def read_linux_server_rss_mb() -> float:
    """Read real Linux kernel VmRSS of `lab/server.py` from /proc if running on Linux."""
    proc_root = Path("/proc")
    if not proc_root.exists():
        return 0.0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            if "lab/server.py" in cmdline:
                for line in (entry / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        kb = int(line.split()[1])
                        return round(kb / 1024.0, 2)
        except Exception:
            continue
    return 0.0


def run_single_cycle(cycle_idx: int) -> dict[str, Any]:
    restarted = ensure_live_server()
    scenario = CIRCADIAN_SCENARIOS[cycle_idx % len(CIRCADIAN_SCENARIOS)]

    turn_latencies_us: list[float] = []
    checks_ok = True
    sample_replies: list[str] = []

    for idx, (prompt, expected_kw) in enumerate(scenario["turns"]):
        actual_prompt = (
            BLINDSPOT_ROTATION[(cycle_idx // len(CIRCADIAN_SCENARIOS)) % len(BLINDSPOT_ROTATION)]
            if (scenario["phase"] == "night_blindspot_seeding" and idx == 0)
            else prompt
        )
        t0 = time.perf_counter_ns()
        res = http_json("POST", "/api/chat", {"text": actual_prompt, "device": "cloud_exp_probe"})
        wall_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        turn_obj = res.get("turn") or {}
        reply = str(turn_obj.get("reply") or "")
        turn_latencies_us.append(float(turn_obj.get("elapsed_us") or wall_us))
        sample_replies.append(reply[:64])
        if expected_kw and expected_kw not in reply:
            checks_ok = False

    sleep_event: dict[str, Any] | None = None
    # Trigger circadian sleep evolution every 32 cycles (every 8 hours at 15-min intervals -> 3x/day longitudinal acceleration)
    if cycle_idx > 0 and cycle_idx % 32 == 0:
        slp = http_json("POST", "/api/circadian_sleep", {"decay_hours": 16.0}, timeout=25.0)
        sleep_event = slp.get("circadian")

    # Exercise Zero-Scaffold Pure-C Genesis Predictive-Coding & Active-Inference Kernel (clean WM per independent probe)!
    http_json("POST", "/api/genesis/shock", {"kind": "reset_wm"}, timeout=5.0)
    g_stim, g_kw = GENESIS_PROBES[cycle_idx % len(GENESIS_PROBES)]
    g_res = http_json("POST", "/api/genesis/stimulate", {"stimulus": g_stim}, timeout=10.0)
    g_out = (g_res.get("result") or {}).get("response", "")
    g_us = (g_res.get("result") or {}).get("elapsed_us", 0.0)
    g_tel = ((g_res.get("genesis") or {}).get("telemetry") or {})
    if g_kw and g_kw not in g_out:
        checks_ok = False

    state_payload = http_json("GET", "/api/state", timeout=5.0)
    st = state_payload["stats"]
    rss_mb = read_linux_server_rss_mb()

    # Run isolated autopilot regression check as well
    ap = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "daily_autopilot.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=45,
    )

    record = {
        "cycle": cycle_idx,
        "ts": round(time.time(), 2),
        "utc_time": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "architecture_version": "v10.0_kary_planner_abduction",
        "phase": scenario["phase"],
        "server_restarted": restarted,
        "scenario_checks_ok": checks_ok,
        "autopilot_healthy": ap.returncode == 0,
        "engine_latencies_us": turn_latencies_us,
        "live_synapses": st.get("live_synapses", 0),
        "recruited_neurons": st.get("recruited_neurons", 0),
        "sdr_bit_entropy": st.get("sdr_bit_entropy", 0.9999),
        "l2_concepts": st.get("l2_concepts_count", 0),
        "l2_schemas": st.get("l2_schemas_count", 0),
        "causal_edges": st.get("causal_edges_count", 0),
        "l3_dialogues": st.get("l3_dialogue_memories", 0),
        "circadian_cycles": st.get("circadian_cycles", 0),
        "cortex_ram_mb": st.get("total_cortex_ram_mb", 0.0),
        "linux_process_rss_mb": rss_mb,
        "genesis_v7": {
            "stimulus": g_stim,
            "pure_c_output": g_out,
            "elapsed_us": g_us,
            "rolling_free_energy": g_tel.get("rolling_free_energy", 0.0),
            "emergent_words": g_tel.get("emergent_chunks", 0),
            "inhibitory_synapses": g_tel.get("world_inhibitory_synapses", 0),
            "conjunctive_nmda_synapses": g_tel.get("world_conjunctive_synapses", 0),
            "higher_order_synapses": g_tel.get("world_higher_order_synapses", 0),
        },
        "sleep_event": sleep_event,
        "sample_reply": sample_replies[-1] if sample_replies else "",
    }
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    with CLOUD_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    once = "--once" in sys.argv

    existing_cycles = 0
    if CLOUD_LOG.exists():
        existing_cycles = sum(1 for ln in CLOUD_LOG.read_text(encoding="utf-8").splitlines() if ln.strip())

    cycle_idx = existing_cycles
    while True:
        try:
            rec = run_single_cycle(cycle_idx)
            print(
                f"[SOMA-Cloud Cycle #{rec['cycle']}] {rec['utc_time']} UTC | "
                f"synapses={rec['live_synapses']:,} | cortex_ram={rec['cortex_ram_mb']}MB | "
                f"rss={rec['linux_process_rss_mb']}MB | healthy={rec['autopilot_healthy']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[SOMA-Cloud Cycle #{cycle_idx} ERROR] {exc}", file=sys.stderr, flush=True)
        if once:
            break
        cycle_idx += 1
        time.sleep(INTERVAL_SEC)


if __name__ == "__main__":
    main()
