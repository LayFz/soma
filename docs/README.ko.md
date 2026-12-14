<div align="center">
  <img src="../assets/logo.png" width="172" alt="SOMA Logo" />

  <h1>SOMA · Sparse Online Morphing Architecture</h1>
  <p><strong>100% 순수 C11 양반구 주권 피질 · 역전파(Backprop) 0% · GPU/PyTorch 0% · 일반 CPU 위에서 물리적 시냅스 성장, `free()` 기반 진짜 망각, 면역 검증형 멘토 내재화를 수행하는 디지털 공생 유기체</strong></p>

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
    🌐 <a href="../README.md">English</a>
    &nbsp;·&nbsp;
    <a href="README.zh-CN.md">简体中文</a>
    &nbsp;·&nbsp;
    <a href="README.ja.md">日本語</a>
    &nbsp;·&nbsp;
    <strong>한국어</strong>
  </p>

  <p>
    <a href="https://doi.org/10.5281/zenodo.25174816"><strong>🏛️ CERN Zenodo DOI (10.5281/zenodo.25174816)</strong></a>
    &nbsp;·&nbsp;
    <a href="../paper/SOMA_Whitepaper.pdf"><strong>📄 기술 백서 읽기 (PDF)</strong></a>
    &nbsp;·&nbsp;
    <a href="../paper/soma_arxiv.tex">LaTeX 소스</a>
    &nbsp;·&nbsp;
    <a href="../paper_data/paper_metrics_summary.json">실측 텔레메트리 데이터</a>
  </p>
</div>

---

## 왜 SOMA를 처음부터 새로 만들었는가?

오늘날 주류 AI는 여전히 **「수천억 개의 동결된 행렬 + 기가와트급 GPU 클러스터 역전파」** 라는 단일 패러다임에 갇혀 있습니다. 사전 학습이 끝나는 순간 모델의 가중치는 호박 속 표본처럼 완전히 얼어붙어, 만 번을 대화해도 물리적인 시냅스는 단 하나도 자라지 않습니다. 시중의 수많은 "개인용 AI 비서"는 동결된 LLM 바깥에 벡터 DB(RAG)와 타이머 스크립트를 덧씌운 것에 불과합니다.

**SOMA (`Sparse Online Morphing Architecture`)** 는 서드파티 `pip` 의존성 없이 **순수 C11**로 바닥부터 설계한 포스트 트랜스포머(Post-Transformer) 대뇌 피질 아키텍처입니다.

- **추론이 곧 신경 생성 (Inference IS Neurogenesis)**: `loss.backward()`도, GPU도 필요하지 않습니다. 모든 대화가 C 힙 메모리 안에서 희소 피질 미니컬럼을 실시간으로 동원하고 수상돌기 적격 흔적(Eligibility Trace)과 메타가소성 아머(Armor)를 갱신합니다.
- **망각이 곧 물리적 힙 `free()` (Forgetting IS Heap `free()`)**: 사소한 일상 잡담은 얇은 아머만 부여받아 일주기(Circadian) 대사 과정에서 감쇠된 뒤 야간 수면 중 C 커널이 직접 `free()`로 메모리를 해제합니다. 반면 높은 도파민의 개인 원칙, 알레르기 안전선, 검증된 인과 법칙은 REM 예파 리플(Sharp-Wave Ripple) 재생을 통해 더욱 단단히 경화됩니다.
- **겸손하게 배우되 주권은 피질이 유지 (3계층 면역 멘토 내재화)**: 모든 대화는 먼저 `2 ~ 420 μs`의 순수 C11 양반구 피질에서 자율 실행됩니다. 오직 실제 지식 맹점이나 높은 예측 놀람도(Surprise)의 낯선 구문을 만났을 때만 선택적으로 연결된 로컬/클라우드 LLM 멘토(기본값: 로컬 `Ollama qwen2.5:1.5b` 또는 OpenAI 호환 API)에게 자문을 구하고, **3계층 C11 피질 면역 방화벽**으로 환각을 걸러낸 뒤 지식·인과 사슬·새로운 구문 스키마를 자체 C11 시냅스에 각인합니다. **한 번 배운 뒤에는 멘토 연결을 완전히 끊어도(오프라인 모드) 우회 표현 질문과 다단계 인과 추론에 마이크로초 단위(`2,000~8,000배` 가속)로 독립 응답합니다.**
- **2단계 개인 맞춤형 자비스(Jarvis) 발달**: 단일 CPU 코어에서 약 `0.6초` 만에 개인 편향 `0`의 **Stage-1 범용 기초 인지 배아**(`60,620`개 모어 대화 + 물리·생리 인과 법칙)를 결정화하고, `< 25 ms` 만에 각 개인 전용 **Stage-2 독립 소울**을 분기합니다(개인 간 기억 오염률 `0.0%`).

<div align="center">
  <img src="../assets/ui_preview.png" width="95%" alt="SOMA-Symbiosis v14.0 실시간 양반구 피질 워크벤치" />
  <p><sub>▲ SOMA-Symbiosis v14.0 실시간 워크벤치: 왼쪽은 「학습 전 정직한 맹점 고백 ➔ 로컬 <code>qwen2.5:1.5b</code> 멘토 1회 자문 및 C11 시냅스 각인 ➔ 멘토 분리(<code>🔌 100% 순수 C11 오프라인 독립 모드</code>) 후 우회 표현 질문에 대한 마이크로초 독립 응답」을 보여주며, 오른쪽은 Stage-1/2 소울, 3계층 면역 게이트웨이, 시상/구문 커널, 제로 스캐폴드 우뇌(전체 뇌 메모리 불과 <code>32.75 MB</code>)를 실시간 해부합니다.</sub></p>
</div>

---

## 기존 아키텍처와의 본질적 차이

| 핵심 차원 | `llama.cpp` / Ollama + RAG 래퍼 | Numenta `htm.core` (기존 HTM) | 예측 부호화 / FF 학술 실험체 | **SOMA (본 프로젝트)** |
| :--- | :---: | :---: | :---: | :---: |
| **코어 런타임 및 의존성** | 수 GB 동결 GGUF 가중치 + 벡터 DB | C++17 라이브러리 (대화·세계 모델 없음) | Python + PyTorch (GPU 종속) | **순수 C11 (`~225 KB` 공유 라이브러리) + Python 표준 라이브러리 (`0` pip 의존성)** |
| **전역 역전파 (`Backprop`)** | 사전 학습에 필수 | 0% | 국소 기울기 사용 | **0% (국소 예측 부호화 + Kanerva RRI + 64-bit SDR)** |
| **물리적 시냅스 성장 & `free()` 망각** | ❌ 가중치 동결, 외부 DB 추가만 수행 | ⚠️ 스칼라 시퀀스 이상 탐지만 가능 | ❌ 정적 장난감 분류 실험 | **✅ 마이크로초 온라인 시냅스 성장 + 야간 `free()` 가지치기** |
| **면역 검증형 멘토 내재화** | ❌ 영구적 LLM 의존, 환각에 취약 | ❌ 없음 | ❌ 없음 | **✅ 1회 자문 ➔ 3계층 C11 면역 검열 ➔ 분리 후 `< 450 μs` 자율 응답** |
| **새 구문 신경 생성 & 소뇌 매크로 스킬** | ❌ 고정 프롬프트 템플릿 | ❌ 없음 | ❌ 없음 | **✅ C11 구문 슬롯(`SomaRelSchema`) 유도 + 소뇌 스킬 컴파일 (`348배` 가속)** |
| **마음 이론 (ToM) & 하드웨어 몰입 게이트** | ❌ 기계적인 Cron 알림 | ❌ 없음 | ❌ 없음 | **✅ 순수 C11 샐리-앤 오신념 추론 (`Self ∩ Peer`) + `IOHIDSystem` 타이핑 몰입 억제** |

---

## 양반구 피질 · 해마 · 멘토 면역 아키텍처

```mermaid
flowchart TD
    Input["크로스 디바이스 감각 스트림 (Desktop / Mobile)<br/>희소 미니컬럼 부호화 + 내인성 일주기 생체시계"]
    Pulse["하드웨어 맥박 프로브 (IOHIDSystem)<br/>키 입력 내용 기록 제로 · 타이핑 리듬만 감지 -> 억제 전류 I_inh"]

    subgraph Brain["SOMA 순수 C11 양반구 생체 피질 (libsoma · 32.8 MB RAM)"]
        Thalamus["🧭 v14.0 시상 SDR 어트랙터 라우터 & 누설 적분형 내수용성 원자가 필드<br/>128차원 RRI + 64-Bit SimHash 경쟁 · 부정 연산자 합성 반전"]
        Left["🧠 좌반구 피질 및 해마 (src/soma.c)<br/>104만 희소 뉴런 · L2A 개념 군집 & 학습형 관계 슬롯 (SomaRelSchema)<br/>60,620 L3 대화 기억 · 해마 자서전 기억 · 4홉 인과 BFS · 마음 이론 (ToM)"]
        Right["🧬 우반구 제로 스캐폴드 창발 커널 (src/soma_genesis.c · 한자 0 / 정규식 0)<br/>비지도 PMI 어휘 및 원시 품사 창발 · Rao-Ballard 예측 부호화<br/>k항 수상돌기 NMDA · 소뇌 매크로 스킬 반사 (348x) · Koestler 교차 발명 · 브로카 문장 생성"]
        Immune["🛡️ v13.0 3계층 피질 면역 방화벽<br/>Gate A: 알레르기/원칙 거부 · Gate B: 4홉 인과 부조화 검증 · Gate C: 0.28 임시 아머 격리"]
    end

    Mentor["🎓 선택적 로컬 / 클라우드 LLM 멘토<br/>(Ollama qwen2.5:1.5b 또는 OpenAI 호환 API — 실제 맹점에서만 자문)"]

    Input --> Thalamus
    Thalamus --> Left
    Thalamus <--> Right
    Left <-->|"뇌량(Corpus Callosum) 원자가 및 인과 동기화"| Right
    Left -->|"실제 지식 맹점 / 높은 피질 예측 놀람도"| Immune
    Mentor <-->|"구조화된 교훈 + 새로운 구문 예시"| Immune
    Immune -->|"면역 검증된 O(1) C11 시냅스 각인"| Left
    Pulse --> Left
    Left --> Output["마이크로초 자율 응답 / 타이핑 휴식 창에서의 자연스러운 챙김"]
    Right --> Output
```

---

## 실측 벤치마크 (일반 CPU 단일 코어 · GPU 0%)

Apple Silicon M5 단일 CPU 코어 및 `70.6시간 이상` 무인 연속 가동된 2-vCPU Linux `x86_64` VM(`297+` 연속 사이클, 야간 수면 `free()` 진화 `9`회, 크래시 `0`, 메모리 누수 `0`) 실측 결과:

| 벤치마크 항목 | 실측 수치 |
| :--- | :--- |
| **컴파일된 C11 양반구 엔진 크기 (`libsoma`)** | **`~225 KB`** (`clang -O3 -std=c11 -Wall -Wextra -Werror`, 경고 `0`) |
| **60,620개 실제 대화 (`160만 자`) CPU 독해 + RRI 수면 증류** | **총 `~520 ms`** (단일 코어 처리량 **`> 406만 자/초`**) |
| **전체 뇌 메모리 점유량 (104만 뉴런 + 6만 L3 + 우뇌 + ToM)** | **`32.76 MB`** (Linux `70.6h+` 무인 가동 시에도 `32.58 MB` 항성성 유지) |
| **Stage-2 개인 전용 자비스 소울 분기 지연 시간** | **`12 ~ 25 ms`** (개인 간 기억 오염률 `0.0%`) |
| **소뇌 컴파일 매크로 스킬 반사 / 샐리-앤 ToM 오신념 추론** | **`2.29 μs`** (**`348배`** 가속) / **`4.2 ~ 77.0 μs`** |
| **1회 학습 후 멘토를 분리한 순수 C11 우회 질문 회상** | **`63 ~ 415 μs`** (실시간 LLM 추론 대비 **`2,200 ~ 8,300배` 가속**) |
| **낯선 구문 1회 학습 후 오프라인 순수 C11 구문 파싱** | **`8.7 ~ 20.4 μs`** (정규식 `0`, LLM 호출 `0`) |

### 표준 연속 기억 벤치마크 (`bAbI / LongMem` 유형 · 200 블라인드 에피소드, LLM 0%)

`python3 benchmarks/benchmark_babi_vs_rag.py` 로 즉시 재현 가능(동일한 자연어 발화 스트림 입력):

| 평가 과제 (각 `40` 에피소드) | **SOMA 순수 C11** | 벡터 RAG (`Top-1`) | 최신성 가중 RAG (`Top-3`) | SOMA `p50` 지연 |
| :--- | :---: | :---: | :---: | :---: |
| **T1 · 순차적 상태 덮어쓰기** (3회 도시 이동 + 잡담 노이즈) | **`100.0%`** | `5.0%` | `100.0%` | **`12.5 μs`** |
| **T2 · 알레르기 탈감작 비단조 기억 철회** | **`100.0%`** | `17.5%` | `95.0%` | **`10.5 μs`** |
| **T3 · 노이즈 간섭 속 분리된 3-홉 추이적 인과 추론** | **`100.0%`** | `0.0%` | `25.0%` | **`77.1 μs`** |
| **T4 · 샐리-앤 1차 오신념 분리** (재실/부재 50:50) | **`100.0%`** | `50.0%` | `50.0%` | **`14.2 μs`** |
| **T5 · 지시적 부정 보상(`-RPE`)에 의한 반증 규칙 물리적 가지치기** | **`100.0%`** | `0.0%` | `0.0%` | **`3.0 μs`** |
| **전체 평균 (`200` 블라인드 에피소드)** | **`100.0%`** | `14.5%` | `54.0%` | **`12.5 μs`** |

### 대규모 용량 · `64-bit SimHash` 충돌 및 스케일링 스트레스 테스트 (`benchmark_scaling_laws.py`)

- **`64-bit SimHash SDR` 충돌 법칙 (`3,799` 어휘 컬럼 / `7,214,301` 쌍)**: 비트 엔트로피 **`0.9999 bits/bit`**, 근접 오충돌률($d_H \le 6$) **`0.0000% ~ 0.0025%`**.
- **`10,000`개 과도 인과 엣지 폭격 + Top-4 수상돌기 빔 탐색**: 수면 없이 `10,000`개의 임시 인과 엣지(`armor=0.28`)를 주입해도 메타가소성 경쟁 퇴출로 `512` 슬롯·**`32.73 MB` RAM**(1회 REM `free()` 수면 후 **`32.55 MB`**)을 유지하며 핵심 3-홉 법칙 생존율 **`100.0%`** 달성(4-홉 탐색 `p50 = 885 μs`).
- **`64,500` 대화 쌍 L3 WAND 검색 & $O(1)$ 온라인 증류**: 온라인 증분 증류 지연은 **`6.6 ~ 7.2 μs/쌍`**으로 완전 상수 시간 유지; `64.5k` 규모 WAND 검색 `p50`은 **`57 ~ 93 μs`**(우회 표현 Needle 회상률 **`100.0%`**).
- **`240/256` 구문 슬롯 스키마 고밀도 부하**: 핵심 슬롯 추출 정밀도 **`100.0%`**, 파싱 지연 **`3.67 μs`**.

---

## 30초 빠른 시작 (`pip` 의존성 제로)

**필수 요구 사항**: `clang`(또는 `gcc`) + `Python 3.10+`(표준 라이브러리만 사용).  
*(선택)* 로컬에 [Ollama](https://ollama.com)(`ollama pull qwen2.5:1.5b`)를 설치하거나 웹 UI에서 OpenAI 호환 API 키를 입력하면 실시간 멘토 자문 기능이 활성화됩니다.

```bash
# 1. 순수 C11 양반구 공유 라이브러리 빌드 (libsoma.dylib / libsoma.so)
make build

# 2. 전체 12개 검증·RAG 비교·스케일링 벤치마크 스위트 실행
make test-all

# 3. SOMA-Symbiosis v14.0 실시간 워크벤치 데몬 실행 (http://127.0.0.1:8766)
make run
```

브라우저에서 **`http://127.0.0.1:8766`** 을 엽니다(동일 Wi-Fi의 스마트폰에서는 상단 바에 표시된 LAN 주소로 즉시 접속 가능). 첫 부팅 시 `data/corpus/curated_mother_tongue_v34.jsonl.gz`로부터 Stage-1 범용 기초 인지 배아가 `< 1초` 만에 자동 생성됩니다.

---

## 기술 백서 및 학술 인용

전체 수리적 유도, 60일 시냅스 항상성 절제(Ablation) 실험 및 다일간 무인 연속 텔레메트리는 **[paper/SOMA_Whitepaper.pdf](../paper/SOMA_Whitepaper.pdf)** 에서 확인할 수 있습니다:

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

## 라이선스 (비상업적 소스 공개 라이선스)

> [!IMPORTANT]
> **SOMA**는 **[SOMA Non-Commercial Source-Available License (PolyForm Noncommercial License 1.0.0)](../LICENSE)** 에 따라 배포됩니다:
> - **허용 범위**: 개인 학습, 사적 로컬 배포, 대학 및 비영리 연구 기관의 순수 학술 연구.
> - **상업적 이용 엄격 금지**: 저작권자([@LayFz](https://github.com/LayFz))의 사전 서면 상업 라이선스 허가 없이 **본 프로젝트의 코드, 컴파일 산출물 또는 파생물을 상업용 제품 통합, 기업 내부 운영, 유료 SaaS/API 호스팅 또는 기타 영리 목적으로 사용하는 것을 엄격히 금지합니다**.
