# Wan/H3 相位与功能恢复：构造与交付记录

日期：2026-12-15。

## 本次解决的问题

把此前关于池化、相位、共同分母与功能响应的限制转成可执行的恢复方案。新增讲义 `wan-h3-phase-recovery`，将原生位置上的 attention 来源写成带 value 标记的测度，推导其配分函数 Z 与加权分子 U 的恢复。

讲义给出公共坐标变换、相位—内容联合矩、规则网格形状因子、局部指数倾斜与混合矩、正权原 token 求积、Bessel/Fejér 谐波恢复、正随机特征与 DEIM 条件更新恢复。完整参考来源与具体构造位于 FFNDS 研究分支的 `research/learning_tree/09_CONSTRUCTIVE_PHASE_RECOVERY.md`、`09A_CONSTRUCTION_LITERATURE.md` 和 `09B_FULL_SPECTRUM_SOLUTIONS.md`。

逐来源匹配 Z_m/U_m 会恢复同一 query 上任意有限来源 logit 偏置的输出族。实际源内容变化则另外匹配指定的源方向特征。两套代表同一原来源集合的摘要可以在同一 query 上连续混合 Z/U；交接点匹配可消除混合系数导数产生的额外项。位置相位、内容扰动、去噪调用与支持切换分别定义。

原 24 项研究机会各增加 consequence、recovery、structure、constructionLink，保持原编号、信息依赖与生命周期。S05 使用入口仿射子空间上的原 norm 二次型；S03 的 DEIM 采样完整 query 行；S10 区分位置相位与事件内容响应。

## 数值与界面

`PhaseRecoveryEvidence.astro` 只读取 `phase-recovery-results.json` 中已执行的 Float64 记录。它包含九个双点 query、64→18 正权原 token 求积的锚点与离锚点记录，以及 Bessel 和 Fejér 的各阶记录。保留原 token ID、原位置、原角度、正权与负核反例。客户端仅切换预渲染记录，局部 custom element 用 AbortController 清理监听，不新增数学引擎。

独立数学脚本另给出一个 64→13 例子：仅匹配 query 响应时，指定合成源方向误差约 0.0592；加入该方向约束后为 1.73e−17。它与界面的 64→18 是两个不同构造例。

脚本身份：

- `reproducible_phase_recovery.py`：SHA-256 `36986121ac33207c485017ad0b8f2928aa29494c9ac5a3849988a6af7650cb35`。
- `math_checks.py`：SHA-256 `4e83296a58eb8eb74493e407341d21ec442d02ecf079a05a46f4033c7ce63981`。

Root 从将要提交的 FFNDS 副本重新执行两个脚本；八项恢复见证及七项数学检查通过，第一份结果与原记录逐字节一致。两仓库共享 JSON 内容一致，记录中的 source_sha256 与脚本匹配。所有结果均为 CPU 合成数学见证；本轮未执行 H3/Wan checkpoint、GPU kernel、完整媒体生成或解码质量评测。

## 验证

- `node portal/scripts/build.cjs --check`：52 个知识对象、61 条关系、150 个算子、10 门课程、17 个 specialist labs，通过。
- `ASTRO_TELEMETRY_DISABLED=1 npm run build`：80 个静态页面构建通过。初次未关闭遥测的构建被自动审查拒绝；后续按安全替代关闭遥测后完成。
- phase recovery、research spectrum、model tower、H3 execution/review 六组 Node 测试：31/31 通过。涵盖记录值、原位置/权重、离锚误差、负核、来源依赖及原机制讲义。
- `tests/unified_learning_core_contracts.js`：通过。
- `tests/gradient_inspection_contracts.js`：通过。
- `tests/python_codegen_contracts.js`：138 项独立 JS/Python 张量数值对齐及导出合同通过。
- 导出器与浏览器回归脚本的 Python 语法检查通过。

离线导出扩展到 19 章，原八章 DOM 与原脚本/样式保留检查通过。新增资源全部内嵌，新增本地链接缺失为零。新章包含一个证据视图、九个 query 面板，KaTeX 错误为零。默认入口改为相位与功能恢复，显式旧章节链接仍保持目的地。

桌面与 360px 浏览器交互尚未执行：当前环境已有本地预览访问限制，本轮未绕过该限制。`browser_h3_execution_review.py` 已加入 19 章、query 切换及响应正负检查，仅完成语法检查。静态构建与数据一致性不作为实机验收。本次保留在研究分支，没有合并到 main。
