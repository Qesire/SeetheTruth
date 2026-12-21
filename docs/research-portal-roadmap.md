# SeetheTruth 2.0｜个人 AI 科研认知门户发展规划

基线：main @ 33e11106df05191794000a576970f2521aea7e24  
日期：2026-12-09

## 1. 研究目标

门户应让读者能重做关键推导。笔记保留推导所需的背景及证据，让相同的数学结构可以用于解释另一篇论文。若由此得到研究问题，记录能够检验它的条件。

从导入论文开始重建推导，缺少前置概念时就地查阅。若一个机理有多种实现，可先用实验比较，再把可复跑的分支连同结论留在笔记里。

主题目录保留视频生成、高效计算、LLM 后训练和 Agent 等研究方向。从横切机理进入时，一条计算性质可以关联不同主题。

## 2. 功能地图

| 模块 | 用户任务 | 实现基础 |
|---|---|---|
| Research Atlas | 按领域、机制、问题进入研究 | 知识对象索引与课程 |
| Paper Reader | 阅读、推导、批注、检索原文 | MDX、KaTeX、来源锚点 |
| Knowledge Base | 查询概念及前置关系 | block_knowledge.js、teaching_curriculum.js |
| Knowledge Drawer / Micro Lab | 保持阅读位置，随读补背景 | UnifiedCore、原生教学实验 |
| Observatory | 用独立仪器查看具体张量或运行记录 | 原生实验室、外部深链接、本地 Python |
| Discovery Studio | 对比方法、修改实验、保存研究假说 | 原生快照、工作台、个人研究记录 |

首页首先展示 Wan 与 H3 的双根系解析图，六个机制阶段沿纵向对齐，共同主题在中间连接两侧。缩放展开焦点分支的讲义摘要，选择主题后在侧栏查看关系理由与来源。研究航道和横切机理继续位于图下，最近读过的论文在个人区显示。打开背景时保留正文位置，手机上的背景面板从底部展开。概念页说明它在方法中的作用。比较页围绕同一个能对齐计算条件的问题组织证据。

## 3. 系统边界与技术选型

门户用 Astro 构建 MDX 页面，通过 KaTeX 渲染公式。交互可用 Web Components，图形按需要使用 SVG 或 Observable Plot。首期门户使用独立 Web 构建目录，原 PC 与 Android 教学产品沿用现有资产策略。

图执行沿用 LearningLab 和 GraphSession。SeetheTruthUnifiedCore 负责调用专项引擎。执行记录可交给 State/Compute Microscope，ObservationSnapshots 提供保存和复跑。

结构化 JSON 用稳定 ID 连接 MDX 内容。算子与专项实验从实际注册表编入目录。作者可以从 arXiv HTML 或 LaTeX 开始，用本地 CLI 和科研 Skills 组织笔记，复杂 PDF 再交给 Docling。Python 用于采集真实证据或生成动画。

个人状态先在本地持久化，并通过文件导出和恢复。私有研究资产使用独立工作区，公开内容须显式选取。

当前骨架使用 Node 标准库生成可浏览静态目录，验证知识模型与真实资产绑定。P1 将同一份知识数据交给 Astro 页面，原型生成器保留为索引检查工具。

## 4. 内容和证据

| 深度 | 读者完成的工作 |
|---|---|
| L1 精读 | 沿笔记完成关键推导，在原文核对条件与证据 |
| L2 机制实验 | 改动方法中的一个量，在原生实验里核对结果 |
| L3 深度研究 | 用可对齐的真实观测比较方法，再从源码解释差异 |

笔记加深时继续使用同一 Paper ID。规划中的个人笔记状态从「待学习」到「可独立推导」，由读者自行选择。内容审校使用 `seed`、`drafted`、`reviewed` 和 `published` 标记。

执行证据沿用对应引擎的分类。原文实验标记为 `PAPER_REPORTED`，个人研究命题标记为 `HYPOTHESIS`。每项证据都应写明来源和条件。文案按[写作原则](../portal/AGENTS.md#写作原则)逐句审校。

## 5. 发展阶段

| 阶段 | 主要交付 | 验收 |
|---|---|---|
| P0 骨架 | 知识种子、资产索引、可浏览目录、任务说明 | 实际注册项可解析；所有种子关系与原生实验路由可校验 |
| P1 随读实验 | Astro 门户、FlashAttention L2、LoRA/PagedAttention L1、概念抽屉、仪器目录 | 阅读时可打开背景并运行实验。需要深入时能进原生实验室，回来后继续阅读 |
| P2 日常入库 | 本地导入 CLI、资产感知 Skill、个人阅读与笔记状态 | 一篇新论文从来源进入知识库并关联现有概念；导出恢复个人状态 |
| P3 比较与探索 | 比较矩阵、可编辑图交接、分叉、研究问题记录 | 同一研究问题连接多篇论文；实验分支可重放并保存回笔记 |
| P4 研究专题 | Wan/DiT、后训练、Agent 专题，真实模型证据与分层图 | 多级视图聚焦实际计算路径；证据与来源可定位 |
| P5 持续演进 | 检索质量、知识补齐、更多仪器与专题 | 依据实际阅读任务记录改进收益 |

P1 同步提供最小 Authoring Skill；P2 将它扩展为日常使用的导入工具。P1 建立快照交接入口，P3 完善可编辑恢复和分支回流。

## 6. P1 工作包与顺序

1. 用 `portal/knowledge/seed.json` 和真实资产索引生成首页与知识详情页。
2. 以两篇 FlashAttention 论文为源，从标准注意力推导可分块的稳定归约，再分析这样组织计算怎样影响 IO。在调用 `paper_patches.js` 处给出教学计算的边界。
3. 把 Softmax 和 Log-Sum-Exp 尽可能放到推导所需的位置。矩阵分块、GPU 存储层级与低秩矩阵用各自的概念入口。首个抽屉运行与在线归约直接相关的微实验。
4. 每个微实验实例持有自己的输入和执行状态，只共享算子定义。在同页三个实例中检查运行、重置和回放是否各自生效。
5. 用 `Snapshots.create` 建快照，验证并恢复后由 `Snapshots.route` 决定实际页面。图进入 `learn.html`，专项执行使用原生页面。读者修改图后可以导出分支。
6. 先给外部工具配观察任务和直达链接。比较标准 Attention 与 FlashAttention 时对齐相同的计算目标，加入 PagedAttention 时说明它减少的另一类开销。
7. 作者用 arXiv 标识、论文文件或 DOI 定位原文。生成的 L1 草稿应能追溯原文，并推荐已有概念和实验。
8. 数值结果与独立参考比较。在浏览器走通阅读和数据导出，确认现有工作台与 Android 的相关回归。

### 工作台交接的实施证据

`observation_snapshots.js` 的快照保存执行输入及回放摘要，`unified_observation_ui.js` 已提供会话交接和观测恢复。要恢复成可编辑图，需要先核验图身份、完整输入及计算结果，随后调用工作台的图加载操作。修改后生成的分支保留父快照指纹。专项实验由原生控制器恢复输入。界面分别标明能恢复观测与能恢复编辑的记录。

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

仪器卡应让读者知道去哪打开工具，以及到哪里看一个具体的量。维护记录保留版本和许可证。工具在各自环境运行，需要进行定量比较时再建立数据适配。是否嵌入取决于浏览器限制、可访问性和加载成本。

## 8. 研究评价

记录新论文的入库耗时。用实际阅读样本检查前置概念能否接到推导中，再看有多少实验可以供另一篇论文复用。对照测量必须说明输入、实际运行路径和统计口径。若结果用于检验假说，应能区分不同预测。

## 9. 开发状态

P0 建立知识种子和目录构建器，并加入论文作者 Skill。P1 改为以四条研究航道和五个横切机理导航，航道直接引用原课程与专项注册表。FlashAttention 已有 L2 草稿，另有 LoRA、PagedAttention 与 RoFormer 的 L1 精读。四种背景概念可以调用 UnifiedCore，运行后的快照经过核验即可交给工作台编辑。

每篇论文都能保存本地采集文件或原生观测快照。带状态轨迹的快照先由原引擎复跑，再交给状态显微镜。工作台导出的分支可以通过文件关联回论文。FlashAttention 笔记已加入可重复采集的 PyTorch SDPA 对照，验证范围为一组输入上 cuDNN 融合与数学后端的前向误差和实际执行路径。

作者导入与 TorchLens 原始 Trace 适配尚未实现。跨设备同步和结合硬件证据的 L3 专著也在规划中。每次交付以最终提交的构建产物和实际测试为依据。
