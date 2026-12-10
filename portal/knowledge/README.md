# 知识对象与关系合同 v1

seed.json 是首批知识对象的手工编辑入口；构建器从原生运行时生成额外资产目录。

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

每条边具备 from、to、type、reason。关系类型：requires、implements、extends、contrasts_with、shares_structure、demonstrated_by、motivates、supports、contradicts。核心关系采用来源锚点 sources；研究关联使用 scope: hypothesis 或 scope: conceptual。关系方向表示 from 对 to 的关系。双向导航由构建索引生成。

## 资产目录

从 operator_contracts.inventory() 与 block_knowledge.get(kind) 获取算子及知识卡；从 teaching_curriculum.lessons 获取课程；从 UnifiedCore.labs 与 describeActions(id) 获取专项域和动作。每条资产保留原身份与能力字段。已验证执行证据以原有能力合同和实际记录为依据。

## 首页导航

navigation.json 选取四条航道和五个横切机理。每条航道引用知识 ID、原生课程 ID 与专项目录 ID，构建会验证其完整覆盖。横切入口为每个论文或仪器保留一段独立的观察任务。

## 论文记录

`seethetruth-paper-evidence-v1` 封装论文 ID、记录名及原始 JSON。导入后在浏览器中按论文保存。相同论文内，内容相同的采集文件只保留一项。模型采集和 Profiler 沿用既有来源标签，观测快照保留复跑和状态游标语义。

## 个人状态和证据

当前浏览器分别保存最近阅读、已查阅和手动掌握状态。待补齐概念沿知识索引中有来源的前置关系推出。原文锚点、笔记、导出恢复与实验分支回流属于后续个人工作区。发布笔记采用显式选择。执行证据沿用原运行时标签；论文报告使用 PAPER_REPORTED；研究假说使用 HYPOTHESIS。
