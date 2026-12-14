<div align="center">
  <img src="../assets/logo.png" width="172" alt="SOMA Logo" />

  <h1>SOMA · 稀疏在线形变架构 (Sparse Online Morphing Architecture)</h1>
  <p><strong>100% 纯 C11 双脑主权皮层 · 0% 反向传播 · 0% GPU/PyTorch · 在普通 CPU 上在线长突触、物理 `free()` 遗忘、向大模型请教并免疫内化的数字共生体</strong></p>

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
    <strong>简体中文</strong>
    &nbsp;·&nbsp;
    <a href="README.ja.md">日本語</a>
    &nbsp;·&nbsp;
    <a href="README.ko.md">한국어</a>
  </p>

  <p>
    <a href="https://doi.org/10.5281/zenodo.25174816"><strong>🏛️ CERN Zenodo DOI (10.5281/zenodo.25174816)</strong></a>
    &nbsp;·&nbsp;
    <a href="../paper/SOMA_Whitepaper.pdf"><strong>📄 阅读英文技术白皮书 (PDF)</strong></a>
    &nbsp;·&nbsp;
    <a href="../paper/soma_arxiv.tex">LaTeX 源码</a>
    &nbsp;·&nbsp;
    <a href="../paper_data/paper_metrics_summary.json">实测遥测数据</a>
  </p>
</div>

---

## 为什么我们要从零创造 SOMA？

主流 AI 依然困在 **「千亿冻结矩阵 + 吉瓦级显卡集群反向传播」** 的单一范式里：模型出厂那一刻权重就彻底冻死（像琥珀里的精美标本），聊一万句也不会长出一根新突触；市面上的“个人助手”，本质只是在冻结大模型外面裹一层向量数据库（RAG）与定时推送脚本。

**SOMA（Sparse Online Morphing Architecture）** 是用 **纯 C11** 从零构建的后 Transformer 原生皮层探索（零第三方 `pip` 依赖）：

- **推理即生长（Inference IS Neurogenesis）**：无需 `loss.backward()`、无需显卡。每一次对话都在 C 堆内存里实时招募稀疏微柱、更新树突资格迹与元可塑性护甲。
- **遗忘即物理凋亡（Forgetting IS Heap `free()`）**：随口琐事仅获薄护甲，随昼夜代谢衰减后在夜间睡眠中由 C 内核直接 `free()` 抹除；高频高多巴胺的主人原则、过敏红线与实测因果，则在 REM 尖波涟漪睡眠回放中愈发稳固。
- **谦逊求学，主权在己（师徒三层免疫内化）**：所有对话优先走 `2 ~ 420 μs` 纯 C11 双脑皮层；仅遇到真实认知盲区或高惊讶度陌生句式时，才按需请教本地/云端大模型导师（默认本地 `Ollama qwen2.5:1.5b` 或任意 OpenAI 兼容接口），经 **三层 C11 皮层免疫防火墙** 过滤幻觉后，将知识、因果与新句法图式直接刻入本地 C 突触。**学过一次后拔掉导师断网，换种口语问法依然能在几百微秒内纯 C 独立应答（提速 `2,000× ~ 8,000×`）。**
- **两阶段专属贾维斯发育**：单核 CPU `~0.6s` 结晶出零个人偏见的 **Stage-1 全人类通用基础认知胚胎**（`60,620` 组母语对话 + 物理生理因果定律），随后在 `< 25 ms` 内为不同独立人类分叉 **Stage-2 专属灵魂**（跨人记忆串扰率 `0.0%`）。

<div align="center">
  <img src="../assets/ui_preview.png" width="95%" alt="SOMA-Symbiosis v14.0 实时双脑共生实验台" />
  <p><sub>▲ SOMA-Symbiosis v14.0 实时双脑实验台：左侧展示「学前诚实盲区 ➔ 请教本地 <code>qwen2.5:1.5b</code> 导师内化入 C 突触 ➔ 拔掉导师切 <code>🔌 100% 纯 C11 断网独立模式</code> 后对同义变体微秒级独立应答」；右侧实时解剖 Stage-1/2 独立灵魂、三层免疫网关、丘脑/句法核与零脚手架右脑（全脑仅 <code>32.75 MB</code>）。</sub></p>
</div>

---

## 与现有开源方案的本质区别

| 核心维度 | `llama.cpp` / Ollama + RAG 套壳 | Numenta `htm.core` (传统 HTM) | 预测编码 / FF 学术实验库 | **SOMA (本项目)** |
| :--- | :---: | :---: | :---: | :---: |
| **底层运行时与依赖** | 数 GB 冻结 GGUF 权重 + 向量库 | C++17 库（无语言/世界模型） | Python + PyTorch (绑死 GPU) | **纯 C11 (`~225 KB` 动态库) + Python 标准库 (`0` pip 依赖)** |
| **全局反向传播 (`Backprop`)** | 预训练重度依赖 | 0% | 局部梯度 | **0%（局部预测编码 + Kanerva RRI + 64-bit SDR）** |
| **聊天物理长突触 / `free()` 真遗忘** | ❌ 权重冻死，仅外挂库增删 | ⚠️ 仅标量序列异常检测 | ❌ 静态分类玩具实验 | **✅ 微秒级在线突触生长 + 夜间 `free()` 凋亡** |
| **师徒免疫内化与拔线独立运行** | ❌ 永久依赖大模型，易盲信幻觉 | ❌ 无 | ❌ 无 | **✅ 请教一次 ➔ 三层 C11 免疫过滤 ➔ 拔掉导师 `< 450 μs` 独立应答** |
| **新句法神经生长 & 小脑宏技能** | ❌ 死板 Prompt 模板 | ❌ 无 | ❌ 无 | **✅ 在线生长 C11 句法槽图式 (`SomaRelSchema`) + 小脑宏技能编译 (`348×` 加速)** |
| **心智理论 (ToM) & 硬件心流憋话门** | ❌ 机械 Cron 定时推送 | ❌ 无 | ❌ 无 | **✅ 纯 C11 萨莉-安妮错误信念 (`Self ∩ Peer`) + `IOHIDSystem` 心流抑制** |

---

## 双脑皮层 + 海马体 + 师徒免疫内化架构

```mermaid
flowchart TD
    Input["跨端感官输入流 (Mac 桌面 / 随身手机)<br/>稀疏微柱编码 + 内源昼夜节律生物钟"]
    Pulse["硬件脉搏探针 (IOHIDSystem)<br/>只听敲击节律，零按键记录 -> 抑制电流 I_inh"]

    subgraph Brain["SOMA 纯 C11 双脑活体皮层 (libsoma · 32.8 MB RAM)"]
        Thalamus["🧭 v14.0 丘脑 SDR 吸引子路由器 & 漏电积分连续效价场<br/>128维 RRI + 64-Bit SimHash 竞争 · 否定算子复合翻转"]
        Left["🧠 左脑皮层与海马体 (src/soma.c)<br/>104万稀疏神经元 · L2A 概念簇 & 可生长关系槽图式 (SomaRelSchema)<br/>60,620 母语 L3 · 海马体自传记忆 · 4跳因果 BFS · 心智理论 (ToM)"]
        Right["🧬 右脑零脚手架涌现核 (src/soma_genesis.c · 0汉字 / 0正则)<br/>无监督 PMI 分词与语法角色涌现 · Rao-Ballard 预测编码<br/>k元树突 NMDA · 小脑宏技能反射 (348x) · Koestler 跨界发明 · 布洛卡造句"]
        Immune["🛡️ v13.0 三层皮层免疫防火墙<br/>门A: 过敏原/戒律否决 · 门B: 4跳因果失调检验 · 门C: 0.28薄护甲可证伪隔离"]
    end

    Mentor["🎓 可选本地 / 云端大模型导师<br/>(Ollama qwen2.5:1.5b 或 OpenAI 兼容接口 — 仅遇真实盲区时请教)"]

    Input --> Thalamus
    Thalamus --> Left
    Thalamus <--> Right
    Left <-->|"胼胝体连续效价与因果同步"| Right
    Left -->|"真实认知盲区 / 高皮层预测惊讶度"| Immune
    Mentor <-->|"结构化知识 + 新语法示例"| Immune
    Immune -->|"免疫核验后 O(1) 刻入 C11 突触"| Left
    Pulse --> Left
    Left --> Output["微秒级纯 C 自主回应 / 停手呼吸窗顺嘴关怀"]
    Right --> Output
```

---

## 实测性能指标（纯 CPU，0 GPU）

基于 Apple Silicon M5 单核 CPU 与 `70.6+` 小时无人值守 Linux `x86_64` 双核云主机实测（连续 `297+` 轮压测、`9` 次夜间睡眠 `free()` 进化、`0` 崩溃、`0` 内存泄漏）：

| 基准维度 | 实测数据 |
| :--- | :--- |
| **纯 C11 双脑动态库体积 (`libsoma`)** | **`~225 KB`** (`clang -O3 -std=c11 -Wall -Wextra -Werror`, `0` 警告，`0` 非注释汉字) |
| **60,620 组真人对话 (`160 万字`) CPU 阅读 + RRI 睡眠蒸馏** | **总计 `~520 ms`**（单核阅读吞吐 **`> 406 万字/秒`**） |
| **全脑总内存占用 (104万神经元 + 6万 L3 + 右脑 + ToM)** | **`32.76 MB`**（云端连续运行 `70.6h+` 稳定在 `32.58 MB`） |
| **Stage-2 独立个人贾维斯灵魂分叉耗时** | **`12 ~ 25 ms`**（跨人私密记忆污染率 `0.0%`） |
| **小脑编译宏技能反射 / 萨莉-安妮心智理论推演** | **`2.29 μs`**（提速 **`348×`**） / **`4.2 ~ 77.0 μs`** |
| **请教一次并拔掉导师后的纯 C11 同义泛化召回** | **`63 ~ 415 μs`**（比实时调大模型快 **`2,200× ~ 8,300×`**） |
| **向导师学过一次陌生新句法后的断网纯 C 解析耗时** | **`8.7 ~ 20.4 μs`**（`0` 正则，`0` 大模型调用） |

### 标准长程记忆与非单调推理盲测对比（类 `bAbI / LongMem`，200 回合，0% LLM）

可通过 `python3 benchmarks/benchmark_babi_vs_rag.py` 一键复现（输入完全相同的自然语言对话流）：

| 标准评测任务（每项 `40` 回合随机盲测） | **SOMA 纯 C11** | 传统向量 RAG (`Top-1`) | 时间衰减向量 RAG (`Top-3`) | SOMA 中位延迟 |
| :--- | :---: | :---: | :---: | :---: |
| **T1 · 状态动态覆盖更新**（3 次跨城搬家 + 闲聊干扰） | **`100.0%`** | `5.0%` | `100.0%` | **`12.5 μs`** |
| **T2 · 过敏康复非单调注销与保留并存** | **`100.0%`** | `17.5%` | `95.0%` | **`10.5 μs`** |
| **T3 · 跨干扰帧离散 3 跳传递因果推演** | **`100.0%`** | `0.0%` | `25.0%` | **`77.1 μs`** |
| **T4 · 萨莉-安妮一阶错误信念分离**（在场/不在场各半） | **`100.0%`** | `50.0%` | `50.0%` | **`14.2 μs`** |
| **T5 · 指代性负反馈 (`-RPE`) 证伪规则物理修剪** | **`100.0%`** | `0.0%` | `0.0%` | **`3.0 μs`** |
| **总计（`200` 回合盲测均值）** | **`100.0%`** | `14.5%` | `54.0%` | **`12.5 μs`** |

### 大规模容量极限与 `64-bit SimHash` 碰撞压测（`benchmark_scaling_laws.py`）

- **`64-bit SimHash SDR` 碰撞率（`3,799` 词柱 / `7,214,301` 组合词对）**：位香农熵 **`0.9999 bits/bit`**，近距误碰撞率（$d_H \le 6$）仅 **`0.0000% ~ 0.0025%`**。
- **`10,000` 条瞬态因果边轰炸 + Top-4 树突束搜索**：不睡眠连续灌入 `10,000` 条薄护甲（`0.28`）噪声因果边，元可塑性竞争淘汰将活跃表严格封顶在 `512` 槽（内存恒定 **`32.73 MB`**，1 次夜间睡眠 `free()` 后回落至 **`32.55 MB`**），8 条 3 跳高护甲核心定律存活率 **`100.0%`**，满载 4 跳搜索中位耗时 **`885 μs`**。
- **`64,500` 组 L3 对话扩展与 $O(1)$ 在线蒸馏**：在线增量蒸馏从 `1.5 万` 扩至 `6.45 万` 对全程稳定在 **`6.6 ~ 7.2 μs/条`**；`6.45 万` 规模下 WAND 检索 `p50` 仅 **`57 ~ 93 μs`**（大海捞针换句召回率 **`100.0%`**）。
- **`240/256` 构式句法图式高密度压测**：94% 满载下核心槽位提取准确率 **`100.0%`**，解析耗时 **`3.67 μs`**（`0%` 语法互相干扰）。

---

## 30 秒极速启动（零 `pip` 依赖）

**环境仅需**：`clang`（或 `gcc`）+ `Python 3.10+`（仅用标准库）。  
*(可选)* 本地安装 [Ollama](https://ollama.com)（`ollama pull qwen2.5:1.5b`）或在网页右上填入任意 OpenAI 兼容接口即可开启师徒请教能力。

```bash
# 1. 编译纯 C11 双脑皮层动态库 (libsoma.dylib / libsoma.so)
make build

# 2. 运行全套 12 组自动化认知、RAG 盲测对比与大规模容量压测矩阵
make test-all

# 3. 启动 SOMA-Symbiosis v14.0 实时跨端共生工作台 (http://127.0.0.1:8766)
make run
```

浏览器打开 **`http://127.0.0.1:8766`**（手机连同一 Wi-Fi 打开顶部局域网地址即可随时随地跨端共聊）。首次启动会在 `< 1s` 内自动从 `data/corpus/curated_mother_tongue_v34.jsonl.gz` 结晶通用基础认知底座。

---

## 技术白皮书与学术引用

完整生物数学推导、60 天突触稳态消融实验与多日墙钟遥测详见 **[paper/SOMA_Whitepaper.pdf](../paper/SOMA_Whitepaper.pdf)**：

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

## 许可证（严禁商业用途许可）

> [!IMPORTANT]
> 本项目采用 **[SOMA Non-Commercial Source-Available License (PolyForm Noncommercial License 1.0.0)](../LICENSE)** 授权：
> - **允许**：个人学习、私人本地部署体验与非营利纯学术研究；
> - **严禁商用**：未经版权所有人（[@LayFz](https://github.com/LayFz)）事先书面商业授权，**严禁将本项目任何代码、编译产物或算法衍生品用于任何商业产品、企业内部生产/经营环境、付费 SaaS/API 托管或商业变现**。
