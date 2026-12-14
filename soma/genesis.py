"""Zero-Scaffold ctypes FFI Bridge for SOMA-Genesis (v7.0).

STRICT SCIENTIFIC INVARIANT:
- 0 Chinese/English natural-language words, 0 regexes (`re` is not even imported),
  0 prompt templates, and 0 string concatenation rules exist in this module.
- Python ONLY maps individual Unicode codepoints <-> uint16 sensory column IDs [4..8191]
  and invokes the pure-C11 dynamical cortex (`src/soma_genesis.c`).
"""

from __future__ import annotations

import ctypes
import json
import platform
import time
from pathlib import Path
from typing import Any

GEN_PAD = 0
GEN_BOS = 1
GEN_EOS = 2
GEN_SEP = 3
GEN_FIRST_RAW = 4
GEN_RAW_MAX = 8192

_SEP_CODEPOINTS = {0x7C, 0x09, 0x2794}          # '|', '\t', arrow codepoint
_QUESTION_CODEPOINTS = {0x3F, 0xFF1F}           # '?', fullwidth '?'
_SKIP_PUNCT_CODEPOINTS = {0x20, 0x0A, 0x0D}     # whitespace only

ROOT_DIR = Path(__file__).resolve().parent.parent
_EXT = "dylib" if platform.system() == "Darwin" else "so"
DEFAULT_LIB_PATH = ROOT_DIR / "soma" / f"libsoma.{_EXT}"

MODE_LABELS = {
    0: "silent",
    1: "predictive_direct_continuation",
    2: "active_inference_free_energy_plan",
    3: "multihop_causal_world_projection",
    4: "epistemic_curiosity_inquiry",
}


class GenTelemetryStruct(ctypes.Structure):
    _fields_ = [
        ("rolling_free_energy", ctypes.c_float),
        ("initial_free_energy", ctypes.c_float),
        ("raw_vocab_seen", ctypes.c_uint32),
        ("emergent_chunks", ctypes.c_uint32),
        ("emergent_roles", ctypes.c_uint32),
        ("emergent_skeletons", ctypes.c_uint32),
        ("world_causal_synapses", ctypes.c_uint32),
        ("world_inhibitory_synapses", ctypes.c_uint32),
        ("world_conjunctive_synapses", ctypes.c_uint32),
        ("world_higher_order_synapses", ctypes.c_uint32),
        ("procedural_skills", ctypes.c_uint32),
        ("working_memory_active", ctypes.c_uint32),
        ("total_experiences", ctypes.c_uint32),
        ("sleep_cycles", ctypes.c_uint32),
        ("last_mode", ctypes.c_int32),
        ("last_expected_free_energy", ctypes.c_float),
        ("last_pragmatic_risk", ctypes.c_float),
        ("last_epistemic_gain", ctypes.c_float),
        ("last_rollout_syms", ctypes.c_uint16 * 8),
        ("last_rollout_count", ctypes.c_uint8),
        ("last_chosen_action", ctypes.c_uint16),
    ]


class RawCodepointSensor:
    """1-to-1 Unicode codepoint <-> sensory column ID transducer (zero segmentation, zero dictionary)."""

    def __init__(self) -> None:
        self.cp2col: dict[int, int] = {}
        self.col2cp: dict[int, int] = {}
        self._next_col = GEN_FIRST_RAW

    def encode(self, text: str, *, grow: bool = True) -> list[int]:
        out: list[int] = []
        for ch in text:
            cp = ord(ch)
            if cp in _SKIP_PUNCT_CODEPOINTS:
                continue
            if cp in _SEP_CODEPOINTS:
                out.append(GEN_SEP)
                continue
            cid = self.cp2col.get(cp)
            if cid is None:
                if not grow or self._next_col >= GEN_RAW_MAX:
                    continue
                cid = self._next_col
                self._next_col += 1
                self.cp2col[cp] = cid
                self.col2cp[cid] = cp
            out.append(cid)
        return out

    def decode(self, cols: list[int]) -> str:
        chars: list[str] = []
        for c in cols:
            if c == GEN_SEP:
                chars.append("|")
            elif c >= GEN_FIRST_RAW and c in self.col2cp:
                chars.append(chr(self.col2cp[c]))
        return "".join(chars)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cp2col": {str(k): int(v) for k, v in self.cp2col.items()},
            "next_col": int(self._next_col),
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        self.cp2col = {int(k): int(v) for k, v in (data.get("cp2col") or {}).items()}
        self.col2cp = {int(v): int(k) for k, v in self.cp2col.items()}
        self._next_col = max(GEN_FIRST_RAW, int(data.get("next_col", GEN_FIRST_RAW)))


class GenesisCortex:
    """Tabula-Rasa Pure-C11 Predictive-Coding & Active-Inference Cognitive Organism."""

    def __init__(self, lib_path: Path = DEFAULT_LIB_PATH) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind()
        self._ptr = self._lib.soma_genesis_create()
        if not self._ptr:
            raise RuntimeError("Failed to allocate SomaGenesis C heap")
        self.sensor = RawCodepointSensor()

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.soma_genesis_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def _bind(self) -> None:
        L = self._lib
        L.soma_genesis_create.argtypes = []
        L.soma_genesis_create.restype = ctypes.c_void_p

        L.soma_genesis_destroy.argtypes = [ctypes.c_void_p]
        L.soma_genesis_destroy.restype = None

        L.soma_genesis_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.soma_genesis_save.restype = ctypes.c_int32

        L.soma_genesis_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.soma_genesis_load.restype = ctypes.c_int32

        L.soma_genesis_observe_raw.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_observe_raw.restype = ctypes.c_float

        L.soma_genesis_induce_morphology.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
        ]
        L.soma_genesis_induce_morphology.restype = ctypes.c_int32

        L.soma_genesis_segment.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_segment.restype = ctypes.c_int32

        L.soma_genesis_expand.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_expand.restype = ctypes.c_int32

        L.soma_genesis_experience_episode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
        ]
        L.soma_genesis_experience_episode.restype = None

        L.soma_genesis_consolidate_syntax.argtypes = [ctypes.c_void_p]
        L.soma_genesis_consolidate_syntax.restype = ctypes.c_int32

        L.soma_genesis_sleep_dream.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.soma_genesis_sleep_dream.restype = ctypes.c_int32

        L.soma_genesis_env_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_genesis_env_step.restype = ctypes.c_float

        L.soma_genesis_select_action.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_select_action.restype = ctypes.c_int32

        L.soma_genesis_respond.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_respond.restype = ctypes.c_int32

        L.soma_genesis_get_telemetry.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GenTelemetryStruct),
        ]
        L.soma_genesis_get_telemetry.restype = None

        L.soma_genesis_get_chunk_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_get_chunk_info.restype = ctypes.c_int32

        L.soma_genesis_get_role_members.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_get_role_members.restype = ctypes.c_int32

        L.soma_genesis_get_operators.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_get_operators.restype = ctypes.c_int32

        L.soma_genesis_query_world_weight.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        L.soma_genesis_query_world_weight.restype = ctypes.c_float

        L.soma_genesis_reset_wm.argtypes = [ctypes.c_void_p]
        L.soma_genesis_reset_wm.restype = None

        L.soma_genesis_snapshot_wm.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        L.soma_genesis_snapshot_wm.restype = ctypes.c_int32

        L.soma_genesis_restore_wm.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        L.soma_genesis_restore_wm.restype = None

        L.soma_genesis_query_conjunctive_weight.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_query_conjunctive_weight.restype = ctypes.c_float

        L.soma_genesis_query_kary_weight.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_query_kary_weight.restype = ctypes.c_float

        L.soma_genesis_plan_chain.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_plan_chain.restype = ctypes.c_int32

        L.soma_genesis_abduce.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_abduce.restype = ctypes.c_int32

        L.soma_genesis_dream_invent.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_dream_invent.restype = ctypes.c_int32

        L.soma_genesis_compile_skill.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_genesis_compile_skill.restype = ctypes.c_int32

        L.soma_genesis_get_skill_count.argtypes = [ctypes.c_void_p]
        L.soma_genesis_get_skill_count.restype = ctypes.c_uint32

        L.soma_genesis_get_skill_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_genesis_get_skill_info.restype = ctypes.c_int32

    def _to_arr(self, cols: list[int]) -> tuple[Any, int]:
        n = len(cols)
        arr_t = ctypes.c_uint16 * max(1, n)
        return (arr_t(*cols) if n > 0 else arr_t(0)), n

    def decode_macro_sym(self, sym: int) -> str:
        arr = (ctypes.c_uint16 * 1)(sym)
        out = (ctypes.c_uint16 * 16)()
        n = int(self._lib.soma_genesis_expand(self._ptr, arr, 1, out, 16))
        return self.sensor.decode([int(out[i]) for i in range(n)])

    def observe_raw_stream(self, text: str) -> float:
        cols = self.sensor.encode(text, grow=True)
        if not cols:
            return 0.0
        arr, n = self._to_arr(cols)
        return float(self._lib.soma_genesis_observe_raw(self._ptr, arr, n))

    def induce_morphology(self, *, min_freq: int = 3, min_cohesion: float = 2.6) -> int:
        return int(self._lib.soma_genesis_induce_morphology(self._ptr, int(min_freq), float(min_cohesion)))

    def segment_text(self, text: str) -> list[str]:
        cols = self.sensor.encode(text, grow=False)
        if not cols:
            return []
        arr, n = self._to_arr(cols)
        out = (ctypes.c_uint16 * 128)()
        mn = int(self._lib.soma_genesis_segment(self._ptr, arr, n, out, 128))
        return [self.decode_macro_sym(int(out[i])) for i in range(mn) if int(out[i]) != GEN_SEP]

    def experience_episode(self, text: str, *, valence: float = 0.0) -> None:
        is_q = 1 if any(ord(ch) in _QUESTION_CODEPOINTS for ch in text) else 0
        cols = self.sensor.encode(text, grow=True)
        if not cols:
            return
        arr, n = self._to_arr(cols)
        self._lib.soma_genesis_experience_episode(self._ptr, arr, n, float(valence), is_q)

    def consolidate_syntax(self) -> int:
        return int(self._lib.soma_genesis_consolidate_syntax(self._ptr))

    def sleep_dream(self, *, dream_rollouts: int = 32) -> int:
        return int(self._lib.soma_genesis_sleep_dream(self._ptr, int(dream_rollouts)))

    def env_step(self, state: str, action: str, outcome: str, *, valence: float = 0.0) -> float:
        s_arr, sn = self._to_arr(self.sensor.encode(state, grow=True))
        a_arr, an = self._to_arr(self.sensor.encode(action, grow=True))
        o_arr, on = self._to_arr(self.sensor.encode(outcome, grow=True))
        return float(self._lib.soma_genesis_env_step(self._ptr, s_arr, sn, a_arr, an, o_arr, on, float(valence)))

    def select_action(self, state: str, actions: list[str], *, epistemic_gamma: float = 0.25) -> dict[str, Any]:
        s_arr, sn = self._to_arr(self.sensor.encode(state, grow=True))
        packed: list[int] = []
        for idx, act in enumerate(actions):
            if idx > 0:
                packed.append(GEN_SEP)
            packed.extend(self.sensor.encode(act, grow=True))
        p_arr, pn = self._to_arr(packed)
        best_g = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        idx = int(
            self._lib.soma_genesis_select_action(
                self._ptr, s_arr, sn, p_arr, pn, float(epistemic_gamma), ctypes.byref(best_g)
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        tel = self.telemetry()
        return {
            "chosen_index": idx,
            "chosen_action": actions[idx] if 0 <= idx < len(actions) else "",
            "expected_free_energy": round(float(best_g.value), 4),
            "pragmatic_risk": tel["last_pragmatic_risk"],
            "epistemic_gain": tel["last_epistemic_gain"],
            "elapsed_us": dt_us,
        }

    def respond(self, stimulus: str, *, epistemic_gamma: float = 0.35) -> dict[str, Any]:
        cols = self.sensor.encode(stimulus, grow=True)
        if not cols:
            return {"response": "", "mode": "silent", "elapsed_us": 0.0}
        arr, n = self._to_arr(cols)
        out = (ctypes.c_uint16 * 128)()
        t0 = time.perf_counter_ns()
        rn = int(self._lib.soma_genesis_respond(self._ptr, arr, n, float(epistemic_gamma), out, 128))
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        resp_text = self.sensor.decode([int(out[i]) for i in range(rn)])
        tel = self.telemetry()
        return {
            "response": resp_text,
            "mode": tel["last_mode_name"],
            "expected_free_energy": tel["last_expected_free_energy"],
            "pragmatic_risk": tel["last_pragmatic_risk"],
            "epistemic_gain": tel["last_epistemic_gain"],
            "mental_rollout": tel["last_rollout_chain"],
            "chosen_remedy": tel["last_chosen_action_word"],
            "elapsed_us": dt_us,
        }

    def query_causal_weight(self, cause: str, effect: str, *, hebbian_baseline: bool = False) -> float:
        c_arr, cn = self._to_arr(self.sensor.encode(cause, grow=False))
        e_arr, en = self._to_arr(self.sensor.encode(effect, grow=False))
        if cn == 0 or en == 0:
            return 0.0
        return round(
            float(
                self._lib.soma_genesis_query_world_weight(
                    self._ptr, c_arr, cn, e_arr, en, 1 if hebbian_baseline else 0
                )
            ),
            4,
        )

    def reset_working_memory(self) -> None:
        self._lib.soma_genesis_reset_wm(self._ptr)

    def snapshot_working_memory(self) -> tuple[list[int], list[float]]:
        syms = (ctypes.c_uint16 * 16)()
        stren = (ctypes.c_float * 16)()
        n = int(self._lib.soma_genesis_snapshot_wm(self._ptr, syms, stren, 16))
        return [int(syms[i]) for i in range(n)], [float(stren[i]) for i in range(n)]

    def restore_working_memory(self, snapshot: tuple[list[int], list[float]]) -> None:
        s_list, f_list = snapshot
        n = min(len(s_list), len(f_list), 16)
        if n <= 0:
            self.reset_working_memory()
            return
        syms = (ctypes.c_uint16 * n)(*s_list[:n])
        stren = (ctypes.c_float * n)(*f_list[:n])
        self._lib.soma_genesis_restore_wm(self._ptr, syms, stren, n)

    def query_conjunctive_weight(self, cause_a: str, cause_b: str, effect: str) -> float:
        a_arr, an = self._to_arr(self.sensor.encode(cause_a, grow=False))
        b_arr, bn = self._to_arr(self.sensor.encode(cause_b, grow=False))
        e_arr, en = self._to_arr(self.sensor.encode(effect, grow=False))
        if an == 0 or bn == 0 or en == 0:
            return 0.0
        return round(
            float(
                self._lib.soma_genesis_query_conjunctive_weight(
                    self._ptr, a_arr, an, b_arr, bn, e_arr, en
                )
            ),
            4,
        )

    def query_kary_weight(self, causes: list[str], effect: str) -> float:
        packed: list[int] = []
        for idx, c in enumerate(causes):
            if idx > 0:
                packed.append(GEN_SEP)
            packed.extend(self.sensor.encode(c, grow=False))
        e_arr, en = self._to_arr(self.sensor.encode(effect, grow=False))
        p_arr, pn = self._to_arr(packed)
        if pn == 0 or en == 0:
            return 0.0
        return round(
            float(self._lib.soma_genesis_query_kary_weight(self._ptr, p_arr, pn, e_arr, en)),
            4,
        )

    def plan_chain(self, init_state: str, goal_state: str = "", *, max_steps: int = 5) -> dict[str, Any]:
        s_arr, sn = self._to_arr(self.sensor.encode(init_state, grow=True))
        g_arr, gn = self._to_arr(self.sensor.encode(goal_state, grow=True))
        out = (ctypes.c_uint16 * 256)()
        val = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        rn = int(
            self._lib.soma_genesis_plan_chain(
                self._ptr, s_arr, sn, g_arr, gn, int(max_steps), out, 256, ctypes.byref(val)
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        decoded = self.sensor.decode([int(out[i]) for i in range(rn)])
        parts = [p for p in decoded.split("|") if p]
        return {
            "actions": parts[:-1] if len(parts) >= 2 else parts,
            "terminal_state": parts[-1] if len(parts) >= 2 else "",
            "full_chain": parts,
            "plan_value": round(float(val.value), 4),
            "elapsed_us": dt_us,
        }

    def abduce_cause(self, observed_effect: str, known_context: str = "") -> dict[str, Any]:
        e_arr, en = self._to_arr(self.sensor.encode(observed_effect, grow=True))
        c_arr, cn = self._to_arr(self.sensor.encode(known_context, grow=True))
        out = (ctypes.c_uint16 * 256)()
        conf = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        rn = int(
            self._lib.soma_genesis_abduce(
                self._ptr, e_arr, en, c_arr, cn, out, 256, ctypes.byref(conf)
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        decoded = self.sensor.decode([int(out[i]) for i in range(rn)])
        parts = [p for p in decoded.split("|") if p]
        return {
            "abduced_root_cause": parts[0] if parts else "",
            "hypothesis_chain": parts,
            "posterior_confidence": round(float(conf.value), 4),
            "elapsed_us": dt_us,
        }

    def dream_invent(self, focus: str = "", *, commit: bool = True) -> dict[str, Any]:
        if focus:
            f_arr, fn = self._to_arr(self.sensor.encode(focus, grow=True))
        else:
            f_arr, fn = (ctypes.c_uint16 * 1)(0), 0
        out = (ctypes.c_uint16 * 256)()
        bscore = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        rn = int(
            self._lib.soma_genesis_dream_invent(
                self._ptr,
                f_arr,
                fn,
                1 if commit else 0,
                out,
                256,
                ctypes.byref(bscore),
            )
        )
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        decoded = self.sensor.decode([int(out[i]) for i in range(rn)])
        parts = [p.strip() for p in decoded.split("|") if p.strip()]

        target_root = parts[0] if len(parts) >= 1 else ""
        target_bottleneck = parts[1] if len(parts) >= 2 else ""
        target_hazard = parts[2] if len(parts) >= 3 else ""
        grafted_mechanism = parts[3] if len(parts) >= 4 else ""
        source_analog_bottleneck = parts[4] if len(parts) >= 5 else ""

        novel_utterance = ""
        if commit and target_root:
            wm_snap = self.snapshot_working_memory()
            self.reset_working_memory()
            gen_out = self.respond(target_root, epistemic_gamma=0.25)
            novel_utterance = str(gen_out.get("response") or "")
            dt_us += float(gen_out.get("elapsed_us") or 0.0)
            self.restore_working_memory(wm_snap)

        return {
            "target_root": target_root,
            "target_bottleneck": target_bottleneck,
            "target_hazard": target_hazard,
            "grafted_mechanism": grafted_mechanism,
            "source_analog_bottleneck": source_analog_bottleneck,
            "bisociation_score": round(float(bscore.value), 4),
            "novel_c_utterance": novel_utterance,
            "committed_dream_synapse": bool(commit and target_root and grafted_mechanism),
            "elapsed_us": round(dt_us, 2),
        }

    def compile_skill(self, init_state: str, goal_state: str) -> int:
        s_arr, sn = self._to_arr(self.sensor.encode(init_state, grow=True))
        g_arr, gn = self._to_arr(self.sensor.encode(goal_state, grow=True))
        if gn == 0:
            return -1
        return int(self._lib.soma_genesis_compile_skill(self._ptr, s_arr, sn, g_arr, gn))

    def list_procedural_skills(self) -> list[dict[str, Any]]:
        cnt = int(self._lib.soma_genesis_get_skill_count(self._ptr))
        out_buf = (ctypes.c_uint16 * 256)()
        st_cnt = ctypes.c_uint32(0)
        inv_cnt = ctypes.c_uint32(0)
        c_val = ctypes.c_float(0.0)
        skills: list[dict[str, Any]] = []
        for idx in range(cnt):
            rn = int(
                self._lib.soma_genesis_get_skill_info(
                    self._ptr,
                    idx,
                    out_buf,
                    256,
                    ctypes.byref(st_cnt),
                    ctypes.byref(inv_cnt),
                    ctypes.byref(c_val),
                )
            )
            if rn > 0:
                decoded = self.sensor.decode([int(out_buf[i]) for i in range(rn)])
                parts = [p for p in decoded.split("|") if p]
                skills.append(
                    {
                        "skill_id": idx,
                        "steps": parts[:-1] if len(parts) >= 2 else parts,
                        "post_goal": parts[-1] if len(parts) >= 2 else "",
                        "step_count": int(st_cnt.value),
                        "invocations": int(inv_cnt.value),
                        "cached_value": round(float(c_val.value), 4),
                    }
                )
        return skills

    def list_emergent_words(self) -> list[dict[str, Any]]:
        tok_buf = (ctypes.c_uint16 * 16)()
        freq = ctypes.c_uint32()
        pmi = ctypes.c_float()
        role = ctypes.c_int32()
        val = ctypes.c_float()
        words: list[dict[str, Any]] = []
        for idx in range(4096):
            n = int(
                self._lib.soma_genesis_get_chunk_info(
                    self._ptr,
                    idx,
                    tok_buf,
                    16,
                    ctypes.byref(freq),
                    ctypes.byref(pmi),
                    ctypes.byref(role),
                    ctypes.byref(val),
                )
            )
            if n > 0:
                words.append(
                    {
                        "chunk_id": idx,
                        "word": self.sensor.decode([int(tok_buf[i]) for i in range(n)]),
                        "freq": int(freq.value),
                        "pmi": round(float(pmi.value), 2),
                        "role_id": int(role.value),
                        "valence": round(float(val.value), 3),
                    }
                )
        words.sort(key=lambda x: (x["freq"], x["pmi"]), reverse=True)
        return words

    def list_emergent_roles(self) -> list[dict[str, Any]]:
        buf = (ctypes.c_uint16 * 64)()
        roles: list[dict[str, Any]] = []
        for r in range(256):
            n = int(self._lib.soma_genesis_get_role_members(self._ptr, r, buf, 64))
            if n >= 2:
                roles.append(
                    {
                        "role_id": r,
                        "members": [self.decode_macro_sym(int(buf[i])) for i in range(n)],
                    }
                )
        return roles

    def list_emergent_operators(self) -> list[str]:
        buf = (ctypes.c_uint16 * 64)()
        n = int(self._lib.soma_genesis_get_operators(self._ptr, buf, 64))
        return [self.decode_macro_sym(int(buf[i])) for i in range(n)]

    def telemetry(self) -> dict[str, Any]:
        st = GenTelemetryStruct()
        self._lib.soma_genesis_get_telemetry(self._ptr, ctypes.byref(st))
        chain = [self.decode_macro_sym(int(st.last_rollout_syms[i])) for i in range(int(st.last_rollout_count))]
        act_w = self.decode_macro_sym(int(st.last_chosen_action)) if int(st.last_chosen_action) > 0 else ""
        return {
            "initial_free_energy": round(float(st.initial_free_energy), 3),
            "rolling_free_energy": round(float(st.rolling_free_energy), 3),
            "raw_vocab_seen": int(st.raw_vocab_seen),
            "emergent_chunks": int(st.emergent_chunks),
            "emergent_roles": int(st.emergent_roles),
            "emergent_skeletons": int(st.emergent_skeletons),
            "world_causal_synapses": int(st.world_causal_synapses),
            "world_inhibitory_synapses": int(st.world_inhibitory_synapses),
            "world_conjunctive_synapses": int(st.world_conjunctive_synapses),
            "world_higher_order_synapses": int(st.world_higher_order_synapses),
            "procedural_skills": int(st.procedural_skills),
            "working_memory_active": int(st.working_memory_active),
            "total_experiences": int(st.total_experiences),
            "sleep_cycles": int(st.sleep_cycles),
            "last_mode_code": int(st.last_mode),
            "last_mode_name": MODE_LABELS.get(int(st.last_mode), "unknown"),
            "last_expected_free_energy": round(float(st.last_expected_free_energy), 4),
            "last_pragmatic_risk": round(float(st.last_pragmatic_risk), 4),
            "last_epistemic_gain": round(float(st.last_epistemic_gain), 4),
            "last_rollout_chain": chain,
            "last_chosen_action_word": act_w,
        }

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        bin_path = str(directory / "genesis.bin").encode("utf-8")
        rc = int(self._lib.soma_genesis_save(self._ptr, bin_path))
        if rc != 0:
            raise RuntimeError(f"soma_genesis_save failed (rc={rc})")
        (directory / "genesis_sensor.json").write_text(
            json.dumps(self.sensor.to_dict(), indent=2),
            encoding="utf-8",
        )

    def load(self, directory: Path) -> bool:
        bin_file = directory / "genesis.bin"
        sen_file = directory / "genesis_sensor.json"
        if not bin_file.exists() or not sen_file.exists():
            return False
        self.sensor.load_dict(json.loads(sen_file.read_text(encoding="utf-8")))
        rc = int(self._lib.soma_genesis_load(self._ptr, str(bin_file).encode("utf-8")))
        return rc == 0
