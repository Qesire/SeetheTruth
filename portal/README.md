# SeetheTruth 研究门户

用原生数值实验检验论文中的数学推导。

## 在计算图上读讲义

启动下方的本地服务后，打开[双模型图谱](http://127.0.0.1:8765/portal/dist/research-tree/)。电脑和横屏手机共用一张可缩放画布。点模型进入主干，点“跨层”沿行地址追踪前后写回，点“源码层”检查当前调用的求值次序。橙线标出选中值的保留区间。

在[H3 分开投影](http://127.0.0.1:8765/portal/dist/research-tree/?model=h3&math=projection&level=source&op=q&line=i0&variant=normal&timing=cuda)里，左侧小尺给出一次局部 CUDA 流计时。也可以点「时标」选 CPU、载入本地记录或回到逻辑次序。内置计时采用 16 行教学输入、随机权重和模型规定的通道宽度。[测量范围和导入格式](docs/atlas-execution-design.md#缩微时标)列出了具体条件。

沿线移动指针可以同时高亮两个端点。橙色虚框表示起点，青色实框表示终点。屏外端点有可点击的缩略图。在计算图点线锁定后，用 `[`、`]` 切换分支，按 `Home` 到起点，`End` 到终点，`Esc` 取消。横屏触摸时直接点线。

可以从 [Wan 的有效键值行](http://127.0.0.1:8765/portal/dist/research-tree/?model=wan&math=address&op=kPacked&step=3&layer=21&level=ops) 运行补零对照，或从 [H3 的联合投影](http://127.0.0.1:8765/portal/dist/research-tree/?model=h3&math=projection&op=q&step=3&layer=21&level=source&variant=fused&qkv=fused&line=i1) 看一次拆分产生三个输出。图上时刻按源码求值或数学依赖定义，实际耗时需要另行采样。模型规格与合成教学读数分别标明。

在主题侧栏点「读完整讲义」，或在计算图点「全文跟读」。打开 [H3 第 21 层的联合归一化](http://127.0.0.1:8765/portal/dist/research-tree/?model=h3&math=mass&op=prob&step=3&layer=21&level=ops&book=05B_H3_SINGLE_STREAM&at=56)，向上读一段会看到组内的加权读出，向下读可以追踪删除视频键如何影响音频的份额。点「加权读取 V」会回到相应的推导。点「实验」可运行移除视频键的合成对照。

侧栏可切换文章、按章节跳转或暂停跟随。当前段落以浅色底标记，图中用实心气泡标出当前动作，橙色虚线框标出它读入的值，蓝色实线框标出直接使用结果的操作。点底部的原文行号可以核对来源。

图谱绘制后，网页会在后台准备实验脚本。网络中断时可以继续看图，恢复连接后会继续加载。若多次尝试都失败，点「运行对照」可沿用当时的选项重试。

[计算图设计与复核方法](docs/atlas-execution-design.md)说明时序、闭包、张量刻度、实现版本和离线导出。构建后可在仓库根目录运行 `node portal/scripts/export-atlas.cjs`，把图谱、40 份讲义与分析的全文和 171 段导读、12 篇结构推导及实验引擎写入 `portal/dist/SeetheTruth-Atlas.html`。

根图谱可下载讲义关系 GEXF。需要逐层分析输入和输出时，可将[完整的直接读边导出到 NetworkX](docs/atlas-execution-design.md#用-networkx-检查跨层读取)。每个操作都带有回到源码层的地址。

## 本地运行

在仓库根目录使用 Node 22.12+ 和 Python 3：

```sh
npm ci --prefix portal
npm run build --prefix portal
python -m http.server 8765 --bind 127.0.0.1
```

[本地门户](http://127.0.0.1:8765/portal/dist/) 可按研究领域进入，也可从同一个机理查找相关论文。打开论文后，首页会提示还有哪些前置概念待掌握。浏览器记录概念是否打开过，掌握状态由读者手动标记。

FlashAttention 的 L2 草稿用整行计算检验分块归约。LoRA、PagedAttention 与 RoFormer 可作为 L1 精读。Log-Sum-Exp、Softmax、RoPE 与 SVD 的背景抽屉可运行 3–5 个节点的原生计算图。已复跑的图可以带着当前参数打开 Learning Studio。SVD 实验使用给定分解，读者可改变截断项数来观察重构误差。

## Wan 四步去噪专题

从「视频与扩散生成」或「时间步与状态转移」进入[首帧固定，Wan 每一步还要重算什么？](http://127.0.0.1:8765/portal/dist/questions/wan-information-flow/)。读者可选目标与来源，在第 0、1 步间比较文本的跨步路径。LayerNorm 示例沿用原生计算图和工作台快照。四步预算按选中的整次调用估算主 MAC，比较位置恢复方案时另查时间与画面。

研究依据为 [FFNDS 学习树 8497046](https://github.com/Qesire/FFNDS/blob/849704617e4cee41cce2f594f3a6d2355de8c076/research/learning_tree/PORTAL_REVIEW.md)。变更参考配置时同步核对 seed 中的固定来源、wan-information-flow.js 中的时间网格、维度和对应测试。

## 从同一辆车看 Wan 和 MiniMax H3

[第四讲](http://127.0.0.1:8765/portal/dist/questions/wan-self-attention/)里，先选择看原来的位置还是跟着车走，再观察一处改动如何传到另一帧。关掉门控，比较读出和写回。[第五讲](http://127.0.0.1:8765/portal/dist/questions/wan-cross-attention/)切换固定镜头与跟拍，把同一次改动分别放在自注意力前后，最后只换文本。两讲末尾可展开完整计算实验，逐项核对原有前向和干预。

让车头经过路灯时响一声喇叭。[H3 的输入和生成循环](http://127.0.0.1:8765/portal/dist/questions/h3-input-loop/)把片中的事件时刻与去噪进度分开。[单流联合读取](http://127.0.0.1:8765/portal/dist/questions/h3-single-stream/)从文字、首帧、音频和视频的共同分配讲起。改动一行，比较 Wan 和 H3 在首次读取、下一层和下一步各能看到什么。

[第六讲](http://127.0.0.1:8765/portal/dist/questions/wan-ffn/)在原生合成计算图上接起 FFN 和下一次自注意力。关门前后，分别修改车头的输入和隐藏激活。再试着删掉两个方向相反的通道，观察门控后的合成变化。[H3 逐行写回](http://127.0.0.1:8765/portal/dist/questions/h3-ffn/)把同一次改动放到倒数第二层与最后一层，在两路预测中查找影响。

[三模型干预对照](http://127.0.0.1:8765/portal/dist/questions/ffn-interventions/)先比较清空激活和关闭写回门各自切断的路径，再把一行的平移移到门前或门后，用合成向量比较 LayerNorm 和 RMSNorm。接下来沿采样写回追踪改动跨步传播的条件。

[对应讲义、推导与源码位置](https://github.com/Qesire/FFNDS/tree/a1795bf5a5ab35c54b2f5c0ca3c2cc611f071d02/research/learning_tree)涵盖 Wan 第一至六讲、H3 三讲、三模型干预对照及研究分支。画面示意用于说明动作，合成实验给出特定输入上的结果，路径图按公开实现标出可能的依赖。

在仓库根目录运行以下测试。最后一项需要 CPU 版 PyTorch 或等效环境。

```sh
node --test portal/tests/wan-self-attention.test.js
node --test portal/tests/wan-cross-attention.test.js
node --test portal/tests/wan-behavior.test.js portal/tests/wan-h3-compare.test.js
node --test portal/tests/wan-write.test.js portal/tests/h3-relay.test.js portal/tests/ffn-interventions.test.js
python portal/tests/browser_reader.py
node tests/wan_i2v_cross_attention_contracts.js
node tests/wan_video_rope3d_contracts.js
python tests/wan_self_attention_oracle.py
```

## 关联本地实验

从论文标题下进入「本地记录」。导入的 JSON 关联到当前论文，由浏览器保存。「导出论文记录」保留这层关联，可在另一浏览器恢复。需要把文件交回采集工具时，使用「导出原始 JSON」。

- **模型采集**使用 `scripts/capture_model_trace.py` 的格式，显示模型修订、模块、权重和梯度统计。来源声明随文件保留。
- **Profiler 记录**使用 `telemetry_capture.py` 的格式，分别显示算子自身 CPU 时间和设备时间。合成记录继续标为合成。
- **原生观测快照**由工作台或专项实验导出。门户先按源引擎复跑，包含状态轨迹时在原有状态显微镜中打开。

marimo 笔记本可调用已有采集器，生成能关联到论文的 JSON。尚未转换的 TorchLens 结果请在 TorchLens 中查看。若手头已有采集文件，可用下方命令封装论文记录。

```sh
node portal/scripts/pack-paper-record.mjs --paper paper:paged-attention --input kv-snapshot.json --output paged-attention-evidence.json
```

### 采集注意力 GPU 记录

在仓库根目录用支持 CUDA 的 PyTorch 2.8 执行下方命令。新目录中的两份 Profiler JSON 可以直接导入。比较报告给出输入条件和误差，并用文件指纹定位对应的采集记录。如果当前 PyTorch 构建支持 FlashAttention，可用 `--fused flash` 采集该后端。

```sh
python -m scripts.capture_attention_profile --fused cudnn --out-dir sdpa-profile
```

构建结果位于 `portal/dist/`。从仓库根目录启动静态服务器即可使用同源的原生工作台。

## 验证与维护

```sh
node portal/scripts/build.cjs --check
node --test portal/tests/*.test.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python portal/tests/browser_reader.py
python portal/tests/browser_paper_evidence.py
```

详情页由[知识种子](knowledge/seed.json)和[运行时索引](scripts/build.cjs)生成。机器可读目录位于 `portal/dist/catalog.json`，单独运行 P0 构建器则输出到 `portal/dist-directory/`。修改内容后按[写作原则](AGENTS.md#写作原则)逐句复查。

- [发展规划](../docs/research-portal-roadmap.md)
- [知识合同](knowledge/README.md)
- [论文作者 Skill](skills/interactive-paper-authoring/SKILL.md)
