# SeetheTruth 2.0｜个人 AI 科研认知门户发展规划

基线：main @ 33e11106df05191794000a576970f2521aea7e24  
日期：2026-12-09

## 1. 北极星：助理解、补背景、拓见解

将论文阅读转化为可复用的研究认识。每次阅读围绕问题、数学对象、计算过程、证据与研究启发展开。以个人使用效率、独立推导能力和可验证的研究发现衡量价值。

主循环：导入论文 → 重构研究逻辑 → 召唤背景知识 → 运行机理实验 → 横向比较 → 分叉探索 → 保存认识。

研究航道：视频与扩散生成、高效模型计算、LLM 后训练、Agent 与认知架构。横切机制：信息路由、在线归约、低秩结构、稀疏性、时间演化、状态与缓存、计算复用、梯度传播。

## 2. 功能地图

| 模块 | 用户任务 | 实现基础 |
|---|---|---|
| Research Atlas | 按领域、机制、问题进入研究 | 知识对象索引与课程 |
| Paper Reader | 阅读、推导、批注、检索原文 | MDX、KaTeX、来源锚点 |
| Knowledge Base | 查询概念及前置关系 | block_knowledge.js、teaching_curriculum.js |
| Knowledge Drawer / Micro Lab | 保持阅读位置，随读补背景 | UnifiedCore、原生教学实验 |
| Observatory | 使用最佳认知仪器与真实模型观测 | 原生实验室、外部深链接、本地 Python |
| Discovery Studio | 对比方法、修改实验、保存研究假说 | 原生快照、工作台、个人研究记录 |

门户首页汇聚专题、机制、论文、仪器四个入口，并提供最近阅读和手动标记的知识状态。阅读页采用正文与背景抽屉；移动端采用可关闭的底部面板。概念页具备定义、作用、数学对象、前置知识、实验和相关论文。比较页围绕共同问题组织证据。

## 3. 系统边界与技术选型

- Web 出版与导航：Astro + MDX、KaTeX、Web Components、SVG；按实际图表需求使用 Observable Plot。
- 计算层：LearningLab、GraphSession、SeetheTruthUnifiedCore、原有专项引擎。
- 观测层：统一执行记录、State/Compute Microscope、ObservationSnapshots。
- 知识层：稳定 ID、结构化 JSON、MDX、构建索引；从真实注册表生成算子与专项实验目录。
- 作者层：本地 CLI、科研 Skills、arXiv HTML/LaTeX、按需 Docling；Python 生成真实证据和动画资产。
- 个人状态：本地持久化、文件导出与恢复；个人研究资产使用独立 private 工作区，公开内容采用显式选取的发布集合。
- 原 PC 与 Android 教学产品沿用现有资产策略；首期门户使用独立 Web 构建目录。

当前骨架使用 Node 标准库生成可浏览静态目录，验证知识模型与真实资产绑定。P1 将同一份知识数据交给 Astro 页面，原型生成器保留为索引检查工具。

## 4. 内容和证据

L1：结构化精读，含原文、问题、假设、核心公式、方法、证据、前置概念和个人认识。
L2：在 L1 上增加可执行机制实验、观察任务、原生实验交接。
L3：在 L2 上增加深入数学抽象、真实观测、源码分析与跨论文对比，按研究问题选取材料。

同一 Paper ID 对应逐步加深的笔记。阅读状态由本人选择：待学习、阅读中、需复习、可独立推导。内容状态采用 seed / drafted / reviewed / published。

执行证据沿用原内核分类；原文实验标识 PAPER_REPORTED，个人研究命题标识 HYPOTHESIS。理论计数、合成计算、模型实测分别标注来源、条件和适用范围。

## 5. 发展阶段

| 阶段 | 主要交付 | 验收 |
|---|---|---|
| P0 骨架 | 知识种子、资产索引、可浏览目录、任务说明 | 实际注册项可解析；所有种子关系与原生实验路由可校验 |
| P1 阅读闭环 | Astro 门户、FlashAttention L2、LoRA/PagedAttention L1、概念抽屉、仪器目录 | 一次完整阅读、补背景、运行实验、进入原生实验室、返回阅读 |
| P2 日常入库 | 本地导入 CLI、资产感知 Skill、个人阅读与笔记状态 | 一篇新论文从来源进入知识库并关联现有概念；导出恢复个人状态 |
| P3 比较与探索 | 比较矩阵、可编辑图交接、分叉、研究问题记录 | 同一研究问题连接多篇论文；实验分支可重放并保存回笔记 |
| P4 研究专题 | Wan/DiT、后训练、Agent 专题，真实模型证据与分层图 | 多级视图聚焦实际计算路径；证据与来源可定位 |
| P5 持续演进 | 检索质量、知识补齐、更多仪器与专题 | 依据实际阅读任务记录改进收益 |

P1 同步提供最小 Authoring Skill；P2 将它扩展为日常使用的导入工具。P1 建立快照交接入口，P3 完善可编辑恢复和分支回流。

## 6. P1 工作包与顺序

1. **知识与导航**：用 portal/knowledge/seed.json、真实资产索引建立首页、论文页、概念页、机制页、仪器页。
2. **首篇阅读**：以 FlashAttention 原论文和 FlashAttention-2 为源，逐步讲解标准注意力、稳定归约、分块算法和 IO 成本；标注现有 paper_patches.js 的教学计算边界。
3. **背景补齐**：Softmax、Log-Sum-Exp、矩阵分块、GPU 存储层级、低秩矩阵。首个抽屉运行与在线归约直接相关的微实验。
4. **微实验与多实例**：独立 host、输入、执行记录、基线和生命周期；共享算子定义。实测同页三实例各自运行、重置、回放。
5. **工作台交接**：Snapshots.create → validate/restore → Snapshots.route。图类型落到 learn.html，专项执行落到其原生页面。提供明确的“打开实验”和“修改后分叉”动作。
6. **仪器与比较**：先采用认知任务卡和深链接；建立标准 Attention / FlashAttention 对比，并扩展至 PagedAttention 的独立成本目标。
7. **作者入口**：输入 arXiv ID/URL、论文文件或 DOI，生成 L1 草稿、前置概念建议、实验候选与来源清单。
8. **验收**：独立参考数值计算，浏览器阅读交互，现有工作台与 Android 回归，个人数据导出验证。

### 工作台交接的实施证据

observation_snapshots.js 现有 create、restore、fork、route；unified_observation_ui.js 现有会话存储交接键和观测恢复。现有快照是执行输入与回放摘要。开发可编辑恢复时，先验证图身份、完整输入与计算结果，再通过工作台原生图加载操作恢复编辑态；修改后创建分支并保留 parent checksum。专项实验使用原生控制器的输入恢复。将观测恢复与可编辑恢复分别标为独立能力。

## 7. 开源仪器复用

| 项目 | 接入形态 | 认知用途 |
|---|---|---|
| [Transformer Explainer](https://github.com/poloclub/transformer-explainer) | 外部深链接 | Transformer 与生成过程 |
| [LLM Visualization](https://github.com/bbycroft/llm-viz) | 外部深链接 | 张量空间与计算路径 |
| [Diffusion Explainer](https://github.com/poloclub/diffusion-explainer) | 外部深链接 | 条件生成与去噪直觉 |
| [BertViz](https://github.com/jessevig/bertviz) | 作者侧或独立页面 | 多头注意力 |
| [Netron](https://github.com/lutzroeder/netron) | 独立仪器 | 模型文件与结构 |
| [marimo](https://github.com/marimo-team/marimo) | 本地作者环境 | 响应式 Python 实验 |
| [TorchLens](https://github.com/johnmarktaylor91/torchlens)、[NNsight](https://github.com/ndif-team/nnsight)、[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | 本地采集与干预 | 真实激活与模型行为 |
| [Distill](https://distill.pub/)、[Manim](https://github.com/ManimCommunity/manim) | 设计参考、作者动画 | 科学视觉表达 |
| [Docling](https://github.com/docling-project/docling) | 按需文档解析 | 复杂 PDF 导入 |

每张仪器卡提供可达入口、适用对象、可观察量、操作任务、版本与许可证核验记录。独立项目运行于自己的环境，跨工具定量研究通过按需数据适配实现。嵌入模式以实际浏览器策略、可访问性与资源预算为依据。

## 8. 研究评价

跟踪入库耗时、前置知识命中、有效阅读路径、可复用实验、独立推导结果、跨论文研究问题及其验证记录。以实际任务样本测量，逐阶段调整。定量对比明确数据类型、模型、硬件、序列长度、实际执行路径和统计口径；研究假说保留预测与可区分实验。

## 9. 开发状态

P0：本次提交提供规划、知识种子、作者 Skill 与目录构建器。  
P1：门户按四条研究航道、五个横切机理、最近阅读与待补齐概念组织。航道复用原课程与专项注册表。仪器任务保留独立项目入口。FlashAttention 提供 L2 草稿，LoRA、PagedAttention 与 RoFormer 提供 L1 精读。四种背景抽屉调用 UnifiedCore 运行原生小图，核验快照后交给工作台编辑。
论文记录已支持模型采集、Profiler 和原生观测快照的本地关联、查看及导出。含状态轨迹的快照由原引擎复跑后交给状态显微镜。工作台导出的分支可以通过文件关联回论文。
FlashAttention 笔记附有可重复采集的 PyTorch SDPA 局部对照。已实测 cuDNN 融合与数学后端，证据范围为单组输入的前向误差与实际执行路径。

待完成：作者导入、TorchLens 原始 Trace 适配、跨设备同步和真实硬件证据驱动的 L3 专著。

验证记录：以最终提交对应的目录构建输出、原生回归测试和真实浏览器记录作为完成依据。
