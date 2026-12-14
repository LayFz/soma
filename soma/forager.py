"""Zero-LLM Autonomous Night Encyclopedic Forager & Multi-Day Health Black-Box Journal (`SOMA v4.2`).

1. Night Encyclopedic Self-Study (`forage_encyclopedic_definition`):
   - Queries human-written Chinese Wikipedia REST API (`zh.wikipedia.org/api/rest_v1/page/summary/<term>`)
     with ZERO external LLMs and ZERO generative APIs.
   - Extracts a clean, concise 1-sentence factual definition so SOMA can autonomously close objective
     daytime curiosity blindspots while sleeping, saving subjective/personal questions for its owner!
2. Multi-Day Flight Recorder (`EvolutionJournal`):
   - Persists longitudinal daily vital signs, self-studied concepts, memory updates, and cortical health
     diagnostics to `evolution_journal.jsonl` so multi-day drift or anomalies are immediately visible.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

QUESTION_TAILS = (
    "是什么原理",
    "是什么意思",
    "是怎么回事",
    "有什么作用",
    "的核心原理是什么",
    "的原理是什么",
    "是什么东西",
    "是什么",
    "指什么",
    "是谁",
)

PAREN_NOISE_RE = re.compile(r"（[^）]{1,48}）|\([^)]{1,48}\)")


def extract_lookup_head(question: str) -> str:
    """Extract clean encyclopedic entity name from a Chinese 'X是什么(原理)' blindspot question."""
    s = question.strip().rstrip("？?。！! ")
    for pre in ("请问", "你知道", "讲讲", "说说", "解释一下", "什么是"):
        if s.startswith(pre) and len(s) > len(pre) + 1:
            s = s[len(pre) :].strip()
    for tail in QUESTION_TAILS:
        if s.endswith(tail) and len(s) > len(tail) + 1:
            s = s[: -len(tail)].strip()
            break
    # Only attempt encyclopedic lookup for clean 2~12 char entity nouns (never gibberish like '石头怎么保鲜')
    if any(k in s for k in ("怎么", "如何", "为什么", "能不能", "好不好", "哪")):
        return ""
    if not (2 <= len(s) <= 12):
        return ""
    return s


def forage_encyclopedic_definition(question: str, *, timeout_sec: float = 2.4) -> str | None:
    """Look up a pure human-written Wikipedia dictionary summary (0% LLM!) for an objective term."""
    term = extract_lookup_head(question)
    if not term:
        return None

    url = f"https://zh.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(term)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "SOMA-Cortical-Forager/4.2 (Non-Commercial Local CPU Research)",
            "Accept-Language": "zh-CN,zh;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None

    if payload.get("type") == "disambiguation":
        return None
    extract = str(payload.get("extract") or "").strip()
    if len(extract) < 8:
        return None

    # Strip pronunciation parentheses and take first concise Chinese sentence (<= 72 chars)
    cleaned = PAREN_NOISE_RE.sub("", extract).replace("\n", " ").strip()
    first_sent = cleaned.split("。", 1)[0].strip()
    if len(first_sent) < 6:
        return None
    if len(first_sent) > 72:
        first_sent = first_sent[:70].rstrip("，,、 ") + "…"
    return first_sent + "。"


class EvolutionJournal:
    """Persistent multi-day cortical health & self-evolution flight recorder."""

    def __init__(self, journal_path: Path) -> None:
        self.path = journal_path

    def record(self, event_type: str, summary: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": round(time.time(), 2),
            "time_str": time.strftime("%m-%d %H:%M:%S"),
            "event": event_type,
            "summary": summary,
            "metrics": metrics or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def recent(self, limit: int = 12) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return []
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
        out.reverse()
        return out
