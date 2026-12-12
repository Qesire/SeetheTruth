# 知识对象与关系合同 v1

在 `seed.json` 中编辑知识对象。原生资产目录由构建器读取运行时注册表生成。

## 对象

每条记录具备 id、type、title、summary、tracks。ID 采用 type:slug，使用稳定英文小写标识。类型为 paper、concept、mechanism、instrument、experiment、question。研究航道使用文件内 tracks 对象的键。

| 类型 | 扩展字段 |
|---|---|
| paper | sources、stage、targetLevel、note。进入 drafted 后提供 outline，含 idea（数学理念）、principle（设计原则）、basis（成立依据） |
| concept | sources、definition、focus，按需提供 principle 和 analogy |
| mechanism | sources；property；transformation |
| instrument | launch（kind、url）；tasks（认知任务） |
| experiment | native（lab、action、source）；task；evidence（能力的声明性质） |
| question | status；prediction；test |

seed 表示知识入口与待扩充的笔记计划，drafted 表示已形成结构化草稿，reviewed 表示人工审校完成，published 表示进入发布集合。L1、L2、L3 对应精读、机制实验、深度研究。

## 关系

每条边具备 `from`、`to`、`type` 和 `reason`。核心关系附来源锚点 `sources`，研究关联可以使用 `scope: hypothesis` 或 `scope: conceptual`。从关联对象返回原对象的链接由构建索引生成。

有效关系类型为 `requires`、`implements`、`extends`、`contrasts_with`、`shares_structure`、`demonstrated_by`、`motivates`、`supports` 或 `contradicts`。公开文案遵循[写作原则](../AGENTS.md#写作原则)，`reason` 应写出两个对象之间的具体联系。

## 资产目录

算子及知识卡来自 `operator_contracts.inventory()` 和 `block_knowledge.get(kind)`。课程沿用 `teaching_curriculum.lessons`，专项域与动作由 `UnifiedCore.labs` 和 `describeActions(id)` 给出。原身份与能力字段存入索引。执行是否已验证取决于原有能力合同和实际记录。

## 首页导航

navigation.json 选取四条航道和五个横切机理。每条航道引用知识 ID、原生课程 ID 与专项目录 ID，构建会验证其完整覆盖。横切入口为每个论文或仪器保留一段独立的观察任务。

## 论文记录

`seethetruth-paper-evidence-v1` 封装论文 ID、记录名及原始 JSON。导入后在浏览器中按论文保存。相同论文内，内容相同的采集文件只保留一项。模型采集和 Profiler 沿用既有来源标签，观测快照保留复跑和状态游标语义。

## 个人状态和证据

最近阅读和概念状态保存在当前浏览器。首页依据有来源的前置关系列出待补齐概念，是否掌握由读者标记。可附原文锚点的个人笔记和阅读状态归档属于后续工作。现有实验分支可通过文件关联回论文，公开笔记须显式选取。

运行结果沿用原运行时的证据标签。引用论文报告时用 `PAPER_REPORTED`，研究假说使用 `HYPOTHESIS`。
