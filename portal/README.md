# SeetheTruth 研究门户

用原生数值实验检验论文中的数学推导。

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

研究依据为 [FFNDS 学习树 d35f764](https://github.com/Qesire/FFNDS/blob/d35f764276099e80cc3e64e6e102fee72bb97a85/research/learning_tree/PORTAL_REVIEW.md)。变更参考配置时同步核对 seed 中的固定来源、wan-information-flow.js 中的时间网格、维度和对应测试。

从上篇的调制输出进入[改一个位置，为什么整行权重都变了？](http://127.0.0.1:8765/portal/dist/questions/wan-self-attention/)。[第四讲推导](https://github.com/Qesire/FFNDS/blob/e9b885266d05d3e18ac9899a7020a7e8843410df/research/learning_tree/04_SELF_ATTENTION.md)对应 G13–G15。选择观察位置、改动位置和通道后，图 01–08 将同一次输入干预从 LN1 跟到门控写回。图 03 独立比较两头共用与分头计算的分母。图 04 的扩展说明另用 128 维头展示真实频率。图 08 既可运行三位置反例，也可合并当前查询下的两个相邻键。

主图沿用单头六通道的 51 节点预设。关闭 RoPE 会把两处旋转换成恒等缩放，门控对照则调整 e2 输入。两侧前向保持相同设置。读出分解的顺序只改变解释。末尾可以逐点复核 51 个节点，或把带有当前干预和对照的计算图交给工作台。[独立 NumPy 复算](https://github.com/Qesire/FFNDS/blob/e9b885266d05d3e18ac9899a7020a7e8843410df/research/learning_tree/check_portal_attention.py)从种子生成数值。

在「视频与扩散生成」打开[提示词没变，为什么同一块背景读到了不同的文字？](http://127.0.0.1:8765/portal/dist/questions/wan-cross-attention/)。[第五讲](https://github.com/Qesire/FFNDS/blob/7ec3ee431b7bea74d8c98877fa660fd20e1fcdd4/research/learning_tree/05_CROSS_ATTENTION.md)接续 G15 残差，沿 G16 文本交叉注意力算到 G17。默认算例中位置 0 的通道 2 差距缩小，整行距离却略微增加。点图 04 中的格子可追踪各项分数如何越过归一化的分界值。图 05 显示每个通道对距离平方的贡献。图 06 可分别检查缓存文本表和缓存输出的误差。

前向来自 89 节点的单头合成图，可交给工作台编辑。图 08 的重复行和四步预算是独立对照，工作台保留实际的四行文本。[独立 NumPy 脚本](https://github.com/Qesire/FFNDS/blob/7ec3ee431b7bea74d8c98877fa660fd20e1fcdd4/research/learning_tree/check_cross_attention.py)验证 128 组输入干预及五种重数。完整版 Android 包的入口和验收命令见 [Android 说明](../android/README.md)。

在仓库根目录运行以下测试。最后一项需要 CPU 版 PyTorch 或等效环境。

```sh
node --test portal/tests/wan-self-attention.test.js
node --test portal/tests/wan-cross-attention.test.js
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
