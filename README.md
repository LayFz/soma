<div align="center">
  <img src="assets/logo.png" width="172" alt="SOMA Logo" />

  <h1>SOMA · Sparse Online Morphing Architecture</h1>
  <p><strong>A Sovereign Pure-C11 Dual-Hemisphere Cortical Organism with Physical Synaptic Growth, Heap-Level Forgetting, and Guarded Mentor Internalization on Commodity CPUs</strong></p>

  <p>
    <a href="https://doi.org/10.5281/zenodo.25174816"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25174816.svg" alt="DOI 10.5281/zenodo.25174816" /></a>
    <img src="https://img.shields.io/badge/Kernel-Pure_C11_(11.7k_LOC)-38bdf8?style=flat-square" alt="Pure C11 Kernel" />
    <img src="https://img.shields.io/badge/Backpropagation-0%25-c084fc?style=flat-square" alt="0% Backpropagation" />
    <img src="https://img.shields.io/badge/GPU_%2F_PyTorch-0%25-2dd4bf?style=flat-square" alt="0% GPU or PyTorch" />
    <img src="https://img.shields.io/badge/Full--Brain_RAM-32.8_MB-fbbf24?style=flat-square" alt="32.8 MB RAM" />
    <img src="https://img.shields.io/badge/Cortical_Latency-2--420_%CE%BCs-a78bfa?style=flat-square" alt="Microsecond Latency" />
    <img src="https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-fb7185?style=flat-square" alt="Non-Commercial License" />
  </p>

  <p>
    🌐 <strong>English</strong>
    &nbsp;·&nbsp;
    <a href="docs/README.zh-CN.md">简体中文</a>
    &nbsp;·&nbsp;
    <a href="docs/README.ja.md">日本語</a>
    &nbsp;·&nbsp;
    <a href="docs/README.ko.md">한국어</a>
  </p>

  <p>
    <a href="https://doi.org/10.5281/zenodo.25174816"><strong>🏛️ CERN Zenodo DOI (10.5281/zenodo.25174816)</strong></a>
    &nbsp;·&nbsp;
    <a href="paper/SOMA_Whitepaper.pdf"><strong>📄 Technical Whitepaper (PDF)</strong></a>
    &nbsp;·&nbsp;
    <a href="paper/soma_arxiv.tex">LaTeX Source</a>
    &nbsp;·&nbsp;
    <a href="paper_data/paper_metrics_summary.json">Empirical Telemetry</a>
  </p>
</div>

---

## Why SOMA?

Modern AI remains locked inside a single paradigm: **hundred-billion-parameter frozen matrices trained via gigawatt GPU backpropagation**. The instant a conventional LLM finishes pretraining, its weights are frozen like an exquisite specimen in amber. You can talk to it ten thousand times and not a single parameter physically grows; most "personal AI assistants" merely wrap a frozen model with an external vector database (RAG) and cron-scheduled prompts.

**SOMA (`Sparse Online Morphing Architecture`)** explores a fundamentally post-Transformer substrate built from scratch in **Pure C11** with **zero third-party Python dependencies**:

- **Inference IS Neurogenesis**: Every interaction physically recruits sparse cortical minicolumns, updates local dendritic eligibility traces, and modulates metaplastic armor directly in C heap memory—with **0% `loss.backward()`** and **0% GPU hardware**.
- **Forgetting IS Physical Heap `free()`**: Trivial chatter receives thin metaplastic armor and decays exponentially until the C kernel physically calls `free()` during nocturnal circadian sleep. High-dopamine personal principles, physiological allergies, and verified causal laws are replayed via sharp-wave ripple REM consolidation and hardened against interference.
- **Humble Learner, Sovereign Cortex (Guarded Mentor Bridge)**: SOMA executes 100% autonomously in pure C11 (`2 ~ 420 μs`). Only when it encounters an authentic epistemic blindspot or high-surprise unfamiliar syntax—and an optional local/cloud LLM Mentor (`Ollama` or OpenAI-compatible API) is connected—does SOMA consult the Mentor, vet the lesson through a **3-Layer C11 Cortical Immune Firewall**, and engrave surviving knowledge & grammar schemas into its own C11 synapses. **Unplug the Mentor afterward, and SOMA answers paraphrased queries, multi-hop causal deductions, and newly learned syntactic frames offline in microseconds (`2,000×–8,000×` faster).**
- **Two-Stage Personal Jarvis Development**: Pretrains an owner-neutral **Stage-1 Universal Base Cognition Embryo** (`60,620` human dialogues + physical/physiological causal laws, `0` personal bias) on a single CPU core in `~0.6s`, then forks isolated **Stage-2 Individual Souls** in `< 25 ms` with `0.0%` cross-person memory leakage.

<div align="center">
  <img src="assets/ui_preview.png" width="95%" alt="SOMA-Symbiosis v14.0 Live Dual-Hemisphere Cortical Workbench" />
  <p><sub>▲ SOMA-Symbiosis Live Workbench: Left shows honest blindspot detection, one-shot local LLM Mentor consultation (<code>qwen2.5:1.5b</code>), and sub-millisecond pure-C11 paraphrase recall after unplugging the Mentor (<code>🔌 Offline Pure-C11 Mode</code>); Right inspects Stage-1/Stage-2 Souls, the 3-Layer Immune Gateway, L1/L2/L3 synapses (<code>32.75 MB</code> RAM), and the Zero-Scaffold Right Hemisphere.</sub></p>
</div>

---

## How SOMA Differs from Existing Architectures

| Dimension | `llama.cpp` / Ollama + RAG / Agent Wrappers | Numenta `htm.core` (Classic HTM) | Predictive Coding / FF Research Repos | **SOMA (This Repository)** |
| :--- | :---: | :---: | :---: | :---: |
| **Core Runtime & Dependencies** | Multi-GB frozen GGUF weights + Vector DB | C++17 library (no dialogue/world model) | Python + PyTorch (GPU-bound) | **Pure C11 (`~225 KB` shared lib) + Python stdlib (`0` pip deps)** |
| **Backpropagation (`loss.backward()`)** | Required during pretraining | 0% | Partial / local gradients | **0% (Local predictive coding + Kanerva RRI + SDR)** |
| **Physical Synaptic Growth & `free()` Apoptosis** | ❌ Frozen weights; external DB append | ⚠️ Scalar sequence anomaly only | ❌ Static toy classification | **✅ Microsecond online growth + nocturnal `free()` pruning** |
| **Guarded Mentor Internalization** | ❌ Permanent runtime LLM dependency; gullible to hallucinations | ❌ None | ❌ None | **✅ Consult once ➔ 3-Layer C11 Immune Vetting ➔ Unplug & run in `< 450 μs`** |
| **Syntactic & Procedural Growth** | ❌ Static prompt templates | ❌ None | ❌ None | **✅ Induces new C11 slot schemas (`SomaRelSchema`) & cerebellar macro-skills (`348×` speedup)** |
| **Social Cognition & Hardware Flow Gate** | ❌ Rigid cron notifications | ❌ None | ❌ None | **✅ Pure-C11 Theory of Mind (`Self ∩ Peer`) + `IOHIDSystem` typing-flow inhibition** |

---

## Dual-Hemisphere Cortical & Hippocampal Architecture

```mermaid
flowchart TD
    Input["Cross-Device Sensory Stream (Desktop / Mobile)<br/>Sparse Minicolumn Encoding + Endogenous Circadian Clock"]
    Pulse["Hardware Flow Probe (IOHIDSystem)<br/>Keystroke Rhythm Only (Zero Keylogging) -> Inhibitory Current I_inh"]

    subgraph Brain["SOMA Pure-C11 Dual-Hemisphere Cortex (libsoma · 32.8 MB RAM)"]
        Thalamus["🧭 v14.0 Thalamic SDR Attractor Router & Leaky Valence Field<br/>128-D RRI + 64-Bit SimHash SDR Competition · Compositional Negator Operator"]
        Left["🧠 Left Hemisphere (src/soma.c)<br/>1.04M Sparse Neurons · L2A Concepts & Learnable Slot Schemas (SomaRelSchema)<br/>60,620 L3 Dialogues · Hippocampal AutoFacts · 4-Hop Causal BFS · Theory of Mind (ToM)"]
        Right["🧬 Right Hemisphere · Zero-Scaffold Genesis (src/soma_genesis.c · 0 CJK / 0 Regex)<br/>Unsupervised PMI Lexical & Proto-POS Emergence · Rao-Ballard Predictive Coding<br/>k-ary Dendritic NMDA · Cerebellar Macro-Skills (348x) · Koestler Bisociation · Broca Attractor"]
        Immune["🛡️ v13.0 Three-Layer Cortical Immune Firewall<br/>Gate A: Allergy/Principle Veto · Gate B: 4-Hop Causal Dissonance · Gate C: Provisional 0.28 Armor"]
    end

    Mentor["🎓 Optional Local / Cloud LLM Mentor<br/>(Ollama qwen2.5:1.5b or OpenAI-Compatible API — Consulted ONLY on Blindspots)"]

    Input --> Thalamus
    Thalamus --> Left
    Thalamus <--> Right
    Left <-->|"Corpus Callosum Valence & Causal Sync"| Right
    Left -->|"Authentic Blindspot / High Cortical Surprise"| Immune
    Mentor <-->|"Structured Lesson + New Syntax"| Immune
    Immune -->|"Vetted O(1) C11 Synaptic Engraving"| Left
    Pulse --> Left
    Left --> Output["Microsecond Autonomous Response / Flow-Gated Proactive Care"]
    Right --> Output
```

### Core Mathematical & Biological Principles

1. **Metaplastic Armor & Physical Heap Apoptosis (`src/soma.c`)**
   Each cortical synapse carries both efficacy $w_{ij}$ and metaplastic armor $S_{ij} \in [0, 1]$, stretching its metabolic time constant exponentially:

   $$\tau_{ij} = \tau_0 \cdot \exp(\beta \cdot S_{ij}), \qquad w_{ij}(t + \Delta t) = w_{ij}(t)\exp\!\left(-\frac{\Delta t}{\tau_{ij}}\right)$$

   Unreinforced casual noise ($S_{ij} \approx 0$) decays below threshold and is physically `free()`d from the C heap during circadian sleep; mentor-taught causal hypotheses enter at provisional thin armor ($S_{ij} = 0.28$), enabling immediate deduction ($\ge 0.25$) without overriding armored world-model laws ($\ge 0.35$), and undergo instant physical apoptosis (`1.33 μs`) upon a single negative dopaminergic prediction error ($\text{RPE} = -1.0$).

2. **Zero-Scaffold Predictive Coding, $k$-ary NMDA & Cerebellar Skill Compilation (`src/soma_genesis.c`)**
   Audited at **`5,320` LOC with `0` hardcoded CJK characters and `0` regular expressions**, the Right Hemisphere segments raw unsegmented text streams (verified on both Chinese and Japanese) via unsupervised PMI chunking, suppresses `99.7%` of spurious bystander correlations (Kamin blocking), detects nonlinear 3-way dendritic coincidences ($A \wedge B \wedge C \implies \text{Crisis}$ with `0.0%` 1-way/2-way false alarms), and compiles successful multi-step plans into cerebellar procedural macro-skills (`797.7 μs ➔ 2.29 μs`, **`348×` speedup**).

3. **De-Scaffolded Thalamic Routing, Leaky Valence & Syntactic Neurogenesis (`v14.0`)**
   - **Leaky-Integrator Interoceptive Valence**: $V_t = 0.60\,V_{t-1} + 0.68\,v(c_t)$ naturally allows terminal recovery or damage predicates to override initial symptom nouns without hardcoded polarity word tables.
   - **Compositional Negator Flipping**: Thalamic routing composes learned negator operators with positive feedback attractors ($\text{NEGATOR} \circ \text{RPE\_POS} \implies \text{RPE\_NEG}$) in `14.6 μs`.
   - **Online Grammar Induction (`soma_induce_rel_schema`)**: When the Mentor parses an unfamiliar colloquial or inverted cause-effect construction once, C11 physically grows a new `SomaRelSchema` neuron (`swapped_slots` auto-detected) and parses future unseen entities in that syntax offline in **`8 ~ 20 μs`**.

---

## Verified Empirical Benchmarks

Measured on a single Apple Silicon M5 CPU core (`0` GPU) and a `70.6+` hour unattended 2-vCPU Linux `x86_64` VM (`297+` continuous cycles, `9` nocturnal sleep evolutions, `0` crashes):

| Metric | Empirical Measurement |
| :--- | :--- |
| **Compiled C11 Dual-Hemisphere Engine (`libsoma`)** | **`~225 KB`** (`clang -O3 -std=c11 -Wall -Wextra -Werror`, `0` warnings) |
| **60,620 Human Dialogues (`1.60M` chars) CPU Reading + RRI Sleep Distillation** | **`~520 ms` total** (`> 4.06M chars/sec` single-core throughput) |
| **Full-Brain Memory Footprint (1.04M Neurons + 60,620 L3 + Genesis + ToM)** | **`32.76 MB`** (`70.6h+` unattended Linux run: `32.58 MB`, `0` leaks) |
| **Stage-2 Individual Jarvis Soul Forking Latency** | **`12 ~ 25 ms`** (`0.0%` cross-soul autofact contamination) |
| **Cerebellar Compiled Macro-Skill Reflex / Sally-Anne ToM False-Belief** | **`2.29 μs`** (`348×` speedup) / **`4.2 ~ 77.0 μs`** |
| **Mentor-OFF Pure-C11 Recall & Paraphrase Generalization (After 1 Lesson)** | **`63 ~ 415 μs`** (**`2,200× – 8,300×` faster** than live LLM inference) |
| **Mentor-OFF Newly Induced Alien Syntax Parsing (`SomaRelSchema`)** | **`8.7 ~ 20.4 μs`** (`0` regex, `0` LLM) |

### Standardized Continual-Memory Benchmark (`bAbI` / `LongMem` Style, 200 Blind Episodes)

Reproducible via `python3 benchmarks/benchmark_babi_vs_rag.py` (identical raw natural-language utterance stream across all systems, `0%` LLM):

| Task (`40` Randomized Episodes Each) | **SOMA Pure-C11** | Vector RAG (`Top-1`) | Vector RAG + Recency (`Top-3`) | SOMA `p50` Latency |
| :--- | :---: | :---: | :---: | :---: |
| **T1 · Sequential State Overwrite** (3 city moves + distractors) | **`100.0%`** | `5.0%` | `100.0%` | **`12.5 μs`** |
| **T2 · Non-Monotonic Allergy Desensitization Retraction** | **`100.0%`** | `17.5%` | `95.0%` | **`10.5 μs`** |
| **T3 · Disjoint 3-Hop Transitive Causal Chaining** | **`100.0%`** | `0.0%` | `25.0%` | **`77.1 μs`** |
| **T4 · Sally-Anne First-Order False-Belief Separation** (`50/50`) | **`100.0%`** | `50.0%` | `50.0%` | **`14.2 μs`** |
| **T5 · Referential `-RPE` Falsified Rule Pruning** | **`100.0%`** | `0.0%` | `0.0%` | **`3.0 μs`** |
| **OVERALL (`200` Blind Episodes)** | **`100.0%`** | `14.5%` | `54.0%` | **`12.5 μs`** |

### Asymptotic Capacity, `64-Bit SimHash` Collision & Stress Scaling (`benchmark_scaling_laws.py`)

- **`64-Bit SimHash SDR` Collision Law (`3,799` vocab columns / `7,214,301` pairs)**: **`0.9999 bits/bit`** Shannon entropy; tight-radius false collision rate ($d_H \le 6$) = **`0.0000% – 0.0025%`**.
- **`10,000`-Edge Causal Bombardment + Top-4 Dendritic Beam BFS**: Under `10,000` unverified `0.28`-armor transient edges without sleep, metaplastic eviction bounds the table at `512` slots (**`32.73 MB` RAM**, dropping to **`32.55 MB`** after 1 REM `free()` cycle) with **`100.0%` survival** of armored 3-hop core chains and **`885 μs`** `p50` full-capacity 4-hop search.
- **`64,500`-Pair Layer-3 WAND & $O(1)$ Online Distillation**: Incremental online distillation stays strictly constant at **`6.6 ~ 7.2 μs/pair`** from `15k` to `64.5k` pairs; WAND retrieval `p50` = **`57 ~ 93 μs`** (`100.0%` paraphrase needle-in-a-haystack recall).
- **`240/256` Construction-Grammar Schema Density**: **`100.0%`** core slot precision at **`3.67 μs`** `p50` parse latency (`0%` grammar interference).

---

## 30-Second Quickstart (Zero `pip` Dependencies)

**Requirements:** `clang` (or `gcc`) + `Python 3.10+` (uses Python standard library only).  
*(Optional)* Install local [Ollama](https://ollama.com) (`ollama pull qwen2.5:1.5b`) or configure any OpenAI-compatible API key in the web UI to enable live Mentor consultation.

```bash
# 1. Compile the Pure-C11 dual-hemisphere shared library (libsoma.dylib / libsoma.so)
make build

# 2. Run the full 12-suite verification, RAG comparison & scaling matrix
make test-all

# 3. Launch the SOMA-Symbiosis v14.0 live workbench daemon (http://127.0.0.1:8766)
make run
```

Open **`http://127.0.0.1:8766`** in your browser (or connect from your phone on the same Wi-Fi via the LAN URL displayed in the top bar). On first boot, SOMA automatically crystallizes the Stage-1 Universal Base Cognition Embryo from `data/corpus/curated_mother_tongue_v34.jsonl.gz` in `< 1s`.

---

## Repository Structure

```text
soma/
├── src/
│   ├── soma.h / soma.c                 # Left-Hemisphere C11 Kernel: L1/L2/L3, Hippocampus, Causal BFS, ToM, Thalamic Router, RelSchemas
│   └── soma_genesis.h / soma_genesis.c # Right-Hemisphere Zero-Scaffold C11 Kernel (0 CJK, 0 Regex): PMI, NMDA, Macro-Skills, Bisociation
├── soma/
│   ├── engine.py                       # ctypes zero-copy bridge & multi-region cortical discourse orchestration
│   ├── genesis.py / genesis_arena.py   # Zero-scaffold Right-Hemisphere bindings & source-purity auditor
│   ├── cortical_experience.py          # Experiential grounding for C11 valence field, thalamic attractors & slot schemas (0 regex)
│   ├── mentor_bridge.py                # v13/v14 LLM Mentor client, 3-Layer C11 Immune Firewall & syntactic neurogenesis (0 regex)
│   ├── soul_profiles.py                # Two-Stage Base-Cognition -> Multi-Person Individual Jarvis Soul manager (0 regex)
│   ├── base_cognition.py / school.py   # Stage-1 pure-CPU mother-tongue reading & Kanerva RRI sleep distillation
│   ├── nursery.py / forager.py         # Foundational cortical curriculum, nocturnal Wikipedia self-study & evolution journal
│   └── pulse.py                        # macOS IOHIDSystem non-intrusive physical typing-rhythm probe
├── lab/
│   ├── server.py                       # Cross-device HTTP daemon, circadian sleep scheduler & `/api/mentor/config` gateway
│   └── index.html                      # Real-time cortical inspector UI with 1-click Mentor Plug/Unplug toggle
├── benchmarks/                         # 10 end-to-end verification suites (v2..v14.0), 60-day endurance & paper ablations
├── paper/                              # Two-column technical whitepaper (`SOMA_Whitepaper.pdf`, LaTeX source & vector figures)
├── paper_data/                         # Longitudinal wall-clock telemetry & benchmark JSON/CSV reports
├── data/corpus/                        # Hebbian-curated 60,620 mother-tongue dialogue corpus (`2.0 MB` compressed)
├── docs/                               # Multilingual documentation (`README.zh-CN.md`, `README.ja.md`, `README.ko.md`)
├── assets/                             # SOMA emblem & live workbench preview
├── LICENSE                             # PolyForm Noncommercial License 1.0.0
├── CITATION.cff                        # Academic citation metadata
└── Makefile                            # One-command build, verification, whitepaper compilation & daemon launcher
```

---

## Technical Whitepaper & Academic Citation

Full mathematical derivations, 60-day synaptic homeostasis ablations, and multi-day unattended wall-clock telemetry are available in **[paper/SOMA_Whitepaper.pdf](paper/SOMA_Whitepaper.pdf)**:

```bibtex
@techreport{layfz2026soma,
  title       = {SOMA v14.0: A Sovereign Pure-C11 Non-Gradient Dual-Hemisphere Cognitive Architecture Unifying 64-Bit SimHash SDRs, Higher-Order k-Ary Dendritic NMDA, Cerebellar Macro-Skills, First-Order Theory of Mind, Guarded Mentor Internalization, and Online Syntactic Neurogenesis on Commodity CPUs},
  author      = {LayFz},
  year        = {2026},
  month       = {12},
  institution = {Zenodo},
  doi         = {10.5281/zenodo.25174816},
  url         = {https://doi.org/10.5281/zenodo.25174816}
}
```

---

## License (Strict Non-Commercial Source-Available)

> [!IMPORTANT]
> **SOMA** is licensed under the **[SOMA Non-Commercial Source-Available License (PolyForm Noncommercial License 1.0.0)](LICENSE)**:
> - **Permitted**: Personal study, private local deployment, and non-profit academic research.
> - **Strictly Prohibited Without Commercial License**: Any commercial product integration, internal enterprise/business use, paid SaaS/API hosting, or commercial monetization without prior written authorization from the copyright holder ([@LayFz](https://github.com/LayFz)).
