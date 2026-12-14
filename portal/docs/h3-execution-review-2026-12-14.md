# H3 执行机制研讨与可视化更新

日期：2026-12-14。

后续完整模型展开见 [Wan/H3 楼层讲义更新](wan-h3-complete-towers-2026-12-14.md)。下文保留当时 13 章版本的范围与验证；后续版本增加完整楼层总图及两篇续讲，共 16 章。

本轮沿执行流程重新整理 H3：先追输入与目标噪声，再辨认原 token、位置和角色，随后观察联合注意力的匹配、归约和写回。候选稀疏方法按实际改变的环节归位。FFNDS 的对应总文为 [05G](https://github.com/Qesire/FFNDS/blob/504fb9020eef462f3e6f9e9fe622b2f24856038b/research/learning_tree/05G_H3_EXECUTION_MECHANISM_REVIEW.md)。

## 阅读入口

| 页面 | 本轮整理的内容 |
| --- | --- |
| questions/multimodal-diffusion-blocks/ | 12 个执行阶段、三个交互入口、候选方法与作用点 |
| geometry/ | 编码单元、原坐标、逻辑块与物理 tile；展平和重排；轴近似的条件 |
| attention/ | 评分、选边、联合归约、跨层响应与文献迁移；保留 05D/05E 的构造 |
| hardware/ | 原生在线注意力的一行手算及分块执行 |
| timeline/ | 原张量版本、反向依赖切片、跨采样步状态 |

现有单文件讲义通过 scripts/export-h3-review.py 更新。导出器保留原八章，增加上述五章及内部链接，默认打开新的机制总览。所有运行脚本、样式、字体与图像内联；尚未纳入的知识条目链接到可核查的仓库源码。外部原论文链接仍需网络。

## 交互直接检查哪些关系

H3ExecutionFlow.astro 消费 h3-execution-contract.js 的固定阶段定义和小型算术见证。它没有注册新的图执行器，也没有产生 H3 权重下的激活记录。

- **执行流程**将请求准备、每步输入投影、层循环及采样写回分开。每个阶段显示读入、运算、输出、保持的信息和固定版本源码。
- **物理布局**为一个原 token 同时显示原地址、新地址、原位置和实际使用的位置。Raster、Cube 与 L/R 交错有不同块成员，原身份保持。视频段内与全局 64 行的起点分别显示。
- **联合读出**用明确给定的 Key/Value 比较完整读取、删除视频 Key、错误的独立来源归一化，以及均值摘要选块。折叠反例检查分轴 RoPE 下内容仍可能跨轴耦合。

音频每声道 100 行时，音频局部 [64,128) 为左 36 行加右 28 行。每声道 128 行只让音频局部边界对齐；另用 8 行上下文作前缀时，全局 [128,192) 仍为左 8 行加右 56 行。后一个是解释起点差异的对照，并非声称 SGLang 默认从全局零点切前缀。

在五 Key 算术例中，只删一条视频边使分母从 12 降到 8；保留的音频总份额从 1/3 升到 1/2。另一组七 Key 例只展示均值评分与指数和排序反转，没有模拟其 RoPE 成因。轴耦合反例使用单位 RMS 的平滑内容及两个旋转平面，在 {0,π/3}² 上得到混合差分 −1/2。

## 本轮修正的事实与限定

1. H3 的原视频 patch 为 (1,2,2) latent，输入行有 96 维；4³ 是后加的 64-token 分组。音频每声道每时刻的一行有 32 维，“左右各 64”也属于分组选择。
2. 固定 SGLang 调用把整个立体声音频作为一个前缀段。按段切 tile 没有自动建立左右声道边界，也没有自动按 prefix 内的视觉 tag 再切段。
3. 改变物理地址时继续携带原位置。按新地址生成 RoPE，或只给媒体坐标归零，会改变相对上下文的原相位关系。
4. 保留跨模态原 logits 后，归一化份额仍受视频质量变化影响。恢复实验要分别处理模态质量、组内 Value 读出及后续有向响应。
5. 分轴旋转不保证内容轴分离。05F 的实际结构核需要内容投影；单侧 Key 摘要只参与候选评分时，选中边继续使用原 Q/K/V。
6. Router-only 在相同层入口下不直接改写已算出的 Q/K；选边变化会改变下游 hidden/QK，即使骨干参数固定。

固定模型来源为 Diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9；VSA-H3 实现为 SGLang 84c9e7677a947d368c0d3ffff5861c9c8c8d07b4。论文实测、源码推断、合成代数及 H3 待测假设在正文分别注明。

## 已完成的验证

| 检查 | 范围与结果 |
| --- | --- |
| h3-execution-contract.test.js | 15 项通过，含手算正例、位置错误、来源份额丢失和非可分反例 |
| 原有 H3 relay 与 Wan/H3 compare | 8 项通过，包含层间传递和条件状态跨步重置 |
| h3-review-build.test.js | 2 项通过；五页的表格和公式输出、资源存在性、请求与层循环边界 |
| Portal 知识索引 | 46 个知识条目、51 条关系校验通过 |
| Astro 构建 | 74 页构建完成 |
| 原统一核心 | UNIFIED_LEARNING_CORE_PASS |
| 原 Python 代码生成 | 138 个 JS/Python tensor parity 检查通过 |
| 原梯度检查 | GRADIENT_INSPECTION_PASS |
| FFNDS 文稿 | 44 段 display math 解析通过；05F 原有 22 段公式完整保留 |

静态构建检查发现原 MDX 配置覆盖默认 GFM 后，Markdown 表格被输出为带竖线的段落。本轮显式启用已锁定的 remark-gfm 4.0.1，为专题表格加入可滚动容器，并加入对应回归。这项改变渲染配置，原算子及数值运行时继续沿用。

导出器另验证 13 章及导航、原八章 DOM、原七段脚本与一段样式保留，新增 40 个小节链接和 50 个章节内 ID 解析，四个模块完全打包，以及二次导出的字节级幂等性。原 HTML 内嵌核心与当前 micro-graph.js 逐字节一致；从该核心执行一行在线注意力，含音频的结果为 2.728350654297487，排除音频后为 1。

## 尚未完成的验证

真实 Chromium 的桌面与 360px 视口交互验收尚未完成。本地浏览器可执行目标缺失，官方 Playwright 下载受到网络 403 限制；云浏览器无法访问该本地预览，随后安全策略拒绝控制错误页。没有将这些尝试计入通过项，也没有尝试绕过浏览器访问限制。

已提供 tests/browser_h3_execution_review.py，可在具备 Chromium 的环境运行。它检查阶段按钮、键盘操作、三种布局与位置策略、音频边界、四种读出，以及可选的单文件章节导航和原核心计算。上述代码通过语法检查；实际浏览器断言仍待执行。

本轮没有运行 H3 权重、GPU profiler 或完整音视频采样。对于质量和加速，下一步应先捕获原 token/位置映射与各模态归约统计，再判断需要哪一种近似。

## 复现

在仓库根目录：

~~~bash
node portal/scripts/build.cjs --check
node --test portal/tests/h3-execution-contract.test.js portal/tests/h3-relay.test.js portal/tests/wan-h3-compare.test.js
~~~

在 portal/ 执行 npm run build 后，回到仓库根目录：

~~~bash
node --test portal/tests/h3-review-build.test.js
python portal/scripts/export-h3-review.py --input INPUT.html --output OUTPUT.html --source-ref feat/research-portal-paper-detail
~~~

导出器需 Python 的 lxml、Node 和 portal 已安装的 esbuild。若使用当前工作环境，可用 $CODEX_PRIMARY_RUNTIME_PYTHON 替换 python。浏览器验收在可用 Chromium 环境执行：

~~~bash
H3_REVIEW_HTML=/absolute/path/OUTPUT.html python portal/tests/browser_h3_execution_review.py
~~~
