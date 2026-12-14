# Wan / H3：从全结构到研究机会谱

更新日期：2026-12-15（Asia/Shanghai）。

## 本次交付

在完整楼层图之后增加两讲：

- `wan-h3-research-spectrum`：沿信息依赖、实际读写、残差写回、采样状态和解码组织 24 个研究机会。
- `wan-h3-literature-audit`：按作用位点、机制、训练条件、速度量纲、质量指标及阅读范围核查近邻。

`ResearchSpectrum.astro` 提供执行阶段、数据寿命、传播边界三种视图。数据由 `model-research-spectrum.json` 提供，含 24 个机会、12 类生命周期与三条因果路径。每个机会记录适用模型、改写性质、原生位置约束、区分性观测、成本、证据和关联分支。

离线讲义由 16 章扩为 18 章，默认打开研究谱；显式旧链接仍指向原章节。导出器对最初八讲的章节 DOM 与原脚本、样式实施保留检查，后续十讲从当前构建结果生成。交互组件呈现来源与推导，不显示虚构的模型测量。

## 机制与来源

H3 固定 Diffusers `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9`，主干配置固定 MiniMax-H3 `199b7d0e1fd95e7b3eafa8c15eca692534142427`。Wan 固定 Wan2.2 `1ea34ff48f87168174e12956e200b1d908b1c5ff`。各讲保留源文件链接。

本轮主要新增：

1. 区分固定条件入口、时间调制后的特征、联合注意力中更新的条件消息。H3 在深度上更新条件状态，在下一次去噪调用重建入口。
2. 分析 AdaLN 控制投影的静态权重与缓存容量；所有计数均为源码算术，未当作实测速度。
3. 按最后一个读者推导条件编码器提前返回、末层仅计算目标 query、先 gather 再执行输出头等精确边界。
4. 从 attention 概率推进到门控与输出投影后的写回误差，再推进到条件中继和双向音画响应。
5. 将 solver 历史纳入完整采样状态，分开媒体时间、去噪时间、层深度与解码 chunk 游标。
6. 对条件状态消元推导深度记忆核，明确它需要状态或历史承接；已有平衡降阶理论只作为数学来源。

新增硬件填充槽与原模型已有 padding 的语义分开；所有候选保持原 token 身份、坐标、模态和还原映射。末层跳过音频的边界限定为仅请求视频的最终去噪调用。

## 文献如何约束候选

ReSS 已有投影后误差及集合交换，ALLOT 已有层与步的后缀误差分配，QUASAR 已有 H3 的 query 自适应尾补。FlashOmni 已讨论双向条件更新，DifFRACT v2 提供冻结路由的跨层解释性近邻。上述构件均作为已有方法与基线。

当前候选研究的是 H3 原生坐标上的动态条件中继、来源可区分的音画响应及其低成本代理。局部探针直接提供局部统计；预测完整后缀响应仍需离线读出基或其他传递近似，其秩、刷新、应用成本与有效性都是待验证内容。

作者结果、源码事实、数学推导和当前项目测量在正文中分别标注。没有新增 H3 / Wan GPU 推理、质量或速度结果。

## 验证记录

以下均在本次文件修改后完成：

| 检查 | 结果与范围 |
| --- | --- |
| 研究谱、模型楼层、H3 执行契约及构建测试 | 26 项通过；包括错误关联 ID 的负例 |
| 知识图构建检查 | 51 节点、58 关系、150 算子、10 课程、17 实验室 |
| Astro 生产构建 | 79 个页面生成成功 |
| 统一教学核心 | 150 算子、68 引导图、10 跨平台课程、17 typed specialist labs 契约通过 |
| 梯度检查契约 | 通过 |
| Python 导出 | 138 个 JS/Python 张量一致性及覆盖路径检查通过 |
| 导出器与浏览器回归脚本 | Python 语法编译通过 |
| 独立数学见证 | 固定 seed 的 CPU Float64 合成正反例通过；未加载 H3/Wan 权重 |
| 离线导出 | 18 章；原八讲、7 段原脚本、1 段原样式通过保留检查；新增本地链接断链为 0 |

真实浏览器交互检查未运行成功：当前环境没有可用的本地 Chromium，浏览器访问本地预览受到限制。新增浏览器脚本覆盖桌面与移动视口、筛选、跨条目跳转、生命周期表及溢出检查；本记录只声明脚本语法与静态构建检查通过。研究分支保留待真实浏览器复核的状态。

## 配套研究档案

完整的 24 项定义、H3 / Wan 分卷、文献审计、优先队列和独立数学见证位于 FFNDS 的 `research/wan-learning-tree` 分支：

- `research/learning_tree/08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md`
- `research/learning_tree/08A_H3_CAUSAL_LIFECYCLE.md`
- `research/learning_tree/08B_WAN_WHOLE_SYSTEM.md`
- `research/learning_tree/08C_LITERATURE_AUDIT.md`
- `research/learning_tree/08D_CONDITIONAL_RELAY.md`
- `research/learning_tree/08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md`
- `research/learning_tree/assets/research_spectrum/`

旧 R01–R10 档案保留，新谱通过关联字段接回既有研究树。
