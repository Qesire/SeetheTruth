# Wan 与 H3 的完整模型楼层

更新：2026-12-14。继续原有红车、路灯、固定镜头与鸣笛故事，把输入、自注意力、文本读取和 FFN 接到全部层栈、输出头、采样器及编解码器。

## 阅读与实现

| 入口 | 本次内容 |
| --- | --- |
| questions/wan-h3-tower/ | 完整主干楼层图；区分层号、去噪步、专家及原 token 身份 |
| questions/wan-model-tower/ | 第七至十一讲；40 层状态链、原几何、head、双专家接力、UMT5 与 VAE |
| questions/h3-model-tower/ | 图文条件、两个 refiner、50 层联合主干、两个目标状态与音画解码 |

ModelTower 读取 model-tower.js 的只读结构描述，每模型静态列出全部 40/50 层。切换专家会改变整套参数路径，每个模型各自保留选中的层号。模型、楼层、上下层、数字定位、键盘导航及算子展开均改变同一组件的状态。该组件不执行权重，也不产生激活或计时记录。

ModelSideTowers 直接消费 src/data/model-towers 中的固定来源 JSON，复用 LayerLedger 的原生 details 交互。Wan 附楼有 27 条文本执行记录、21 条 VAE 编码与 25 条解码记录。H3 附楼分别有 27 个视觉条件 block、64 个图文 block、20 个视觉编码条目、2 个 refiner、36 个视觉解码 block、25 个参考音频编码条目与 7 个 BigVGAN stage。stage 内继续列出残差单元、卷积、激活及并行分支。

原统一学习运行时保持原有执行入口。新视图属于源码结构浏览，没有登记第二套数学算子或伪造模型运行 trace。

## 关键事实与传播边界

- Wan2.2 I2V A14B 两专家各有 40 层。单次前向进入所选专家；高低专家之间经速度读出和采样器传递 16 通道 latent。
- 官方 Wan 40 步、条件/无条件两次前向，与既有 FFNDS 四步 HHLL、关闭显式 CFG 的实例分开。UniPC 的历史状态在正文注明。
- Wan Q/K 在 5120 维投影上做 RMSNorm 再拆头；H3 在拆成 56×128 后对每头做 RMSNorm。
- H3 主干 50 层与 Qwen 条件 hidden_states[50] 分属两套层号。Qwen 配置含 64 层，当前接口执行完整条件模型再读中间态；截断时必须保留原 final norm 边界。
- H3 block 内 AdaLN 按时间与模态选择；最终 norm_out 仅按时间选择。两个输出头先处理全部行，再各取相应模态。
- 单独替换 H3 block20 音频 FFN 写回，block21 视频自身 Q/K/V 保持，但联合 attention 可读取改变的音频 K/V；block22 视频 Q/K/V 才可能继承这次改变。
- H3 视频 VAE 编码为六级因果 CNN，解码为 36 层非因果 ViT，按时空 tile/chunk 运行。两端几何与主干各自登记。

固定来源：Wan 1ea34ff48f87168174e12956e200b1d908b1c5ff；H3 官方配置 199b7d0e1fd95e7b3eafa8c15eca692534142427；Diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9。Qwen3-VL 内部连线另核对 Transformers v4.57.1。

## 验证结果

| 检查 | 实际结果与范围 |
| --- | --- |
| model-tower.test.js | 4 项通过：来源索引/独立参数、维度接口、子层依赖、末层交接；含越界与错误专家反例 |
| model-tower-build.test.js | 2 项通过：三页各含完整 40/50 层，附楼末层与 Qwen 中间读出存在，公式/表格正常编译 |
| H3 execution、relay、compare 与已有 build 检查 | 25 项通过；合并本轮两组共 31 项 |
| Portal 索引 | 49 个条目、55 条关系校验通过 |
| Astro | 77 页构建完成 |
| 原统一核心 | UNIFIED_LEARNING_CORE_PASS |
| 原 Python 代码生成 | 138 个 JS/Python tensor parity 检查通过 |
| 原梯度检查 | GRADIENT_INSPECTION_PASS |
| 离线导出 | 16 章及 16 组导航；原八章 DOM、七段脚本、一段样式保持；新增范围 75 个小节链接、88 个 ID 无断链 |
| 离线资源与重复导出 | 5 个打包模块，样式/字体/图片全部内联；二次导出字节一致 |

浏览器验收仍未执行。此前已确认本地 Chromium 缺失，官方安装下载受到网络限制，云浏览器访问本地预览也受到策略阻挡。本轮没有尝试绕过限制。browser_h3_execution_review.py 已更新为 16 章，并加入 1440/360 视口的完整楼层、专家切换、键盘与离线导航用例；仅完成 Python 语法检查。

本轮没有新的 H3/Wan 权重采样、GPU profiler 或逐层语义测量。源码结构的完成与真实功能剖析分别登记。

## 复现

~~~bash
node portal/scripts/build.cjs --check
node --test portal/tests/model-tower.test.js
cd portal
npm run build
cd ..
node --test portal/tests/model-tower-build.test.js portal/tests/h3-execution-contract.test.js portal/tests/h3-review-build.test.js portal/tests/h3-relay.test.js portal/tests/wan-h3-compare.test.js
python portal/scripts/export-h3-review.py --input INPUT.html --output OUTPUT.html --source-ref feat/research-portal-paper-detail
~~~

导出从已有单文件更新八个生成章节，其中五个为上一版 H3 专题，三个为本次完整模型讲义。默认进入 wan-h3-tower；显式指定旧章节 hash 继续进入原章节。发布交付使用最终提交 SHA 替换 source-ref。
