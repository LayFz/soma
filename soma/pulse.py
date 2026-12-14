"""'Listen to Pulse, Never Spy' Physical Presence Probe (macOS IOHIDSystem Idle Sensor)."""

from __future__ import annotations

import datetime
import re
import subprocess
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class PulseState:
    state: str
    idle_seconds: float
    burst_density: float
    inhibitory_current: float
    description: str


class MacPulseProbe:
    """Reads macOS hardware HIDIdleTime without keylogging or screen spying."""

    def __init__(self) -> None:
        self._samples: deque[tuple[float, bool]] = deque(maxlen=30)
        self._override: str | None = None

    def set_override(self, mode: str | None) -> None:
        self._override = mode if mode in {"deep_flow", "breathing_window", "asleep"} else None

    @staticmethod
    def read_hid_idle_sec() -> float:
        try:
            proc = subprocess.run(
                ["ioreg", "-c", "IOHIDSystem", "-d", "4"],
                capture_output=True,
                text=True,
                timeout=1.2,
            )
            m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', proc.stdout)
            if m:
                return int(m.group(1)) / 1_000_000_000.0
        except Exception:
            pass
        return 40.0

    def sample(self, now: float | None = None) -> PulseState:
        ts = now if now is not None else time.time()

        if self._override == "deep_flow":
            return PulseState(
                state="deep_flow",
                idle_seconds=0.6,
                burst_density=0.94,
                inhibitory_current=0.75,
                description="模拟脉搏: 键盘高频敲击心流态 (忙时不扰, I_inh=0.75)",
            )
        if self._override == "breathing_window":
            return PulseState(
                state="breathing_window",
                idle_seconds=38.0,
                burst_density=0.20,
                inhibitory_current=0.0,
                description="模拟脉搏: 刚停手歇气窗口 (抑制门敞开, I_inh=0.00)",
            )
        if self._override == "asleep":
            return PulseState(
                state="asleep",
                idle_seconds=3600.0,
                burst_density=0.0,
                inhibitory_current=2.0,
                description="模拟脉搏: 深夜静息睡眠态 (强制静默, I_inh=2.00)",
            )

        idle_sec = self.read_hid_idle_sec()
        self._samples.append((ts, idle_sec < 8.0))
        cutoff = ts - 300.0
        recent = [a for t, a in self._samples if t >= cutoff]
        density = sum(1 for a in recent if a) / max(1, len(recent))

        hour = datetime.datetime.fromtimestamp(ts).hour
        if (2 <= hour < 7) and idle_sec > 900:
            return PulseState(
                state="asleep",
                idle_seconds=round(idle_sec, 1),
                burst_density=round(density, 2),
                inhibitory_current=2.0,
                description=f"深夜静息 ({idle_sec/60:.0f}m 未触碰) -> 静默守护",
            )
        if idle_sec < 6.0 and density >= 0.65:
            return PulseState(
                state="deep_flow",
                idle_seconds=round(idle_sec, 1),
                burst_density=round(density, 2),
                inhibitory_current=0.75,
                description=f"高频敲击心流中 (idle={idle_sec:.1f}s) -> 憋在嘴边不打岔",
            )
        if 12.0 <= idle_sec <= 1200.0:
            return PulseState(
                state="breathing_window",
                idle_seconds=round(idle_sec, 1),
                burst_density=round(density, 2),
                inhibitory_current=0.0,
                description=f"停手呼吸空档 (歇息 {idle_sec:.0f}s) -> 允许突触自然搭话",
            )
        return PulseState(
            state="light_activity",
            idle_seconds=round(idle_sec, 1),
            burst_density=round(density, 2),
            inhibitory_current=0.15,
            description=f"轻度操作中 (idle={idle_sec:.1f}s) -> 温和抑制琐碎闲聊",
        )
