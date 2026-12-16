# 研究树的来源与阶段对齐

本轮以 SeetheTruth `efc8a1456b82c6345940d060c44d1ca0cb650b05` 为界面基线，核对 FFNDS 的 [research/wan-learning-tree 固定提交 d8cd237a](https://github.com/Qesire/FFNDS/tree/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree)。源目录 85 个文件共 1,696,952 字节；文件逐一与该 Git 树的 blob SHA-1 核对。最后同步的后继提交修改 2 份文件、新增 7 份文件，其中新增第十一讲与模态分块反例。讲义内容保持原样，门户整理其阅读入口、摘要和连接。

## 六阶段按机制对齐

原视图将 Wan 的学习顺序与 H3 的执行位点放在相邻列。现在两侧共同使用条件编码、入口与坐标、注意力、残差与 FFN、输出与采样、解码六个阶段。阶段 ID 来自 [整模型研究谱](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/assets/research_spectrum/model-research-spectrum.json)。原讲义顺序继续在 FFNDS README 中保存。

40 份顶层源讲义各出现一次：Wan 16 份、H3 15 份、两侧共用 9 份。`05G` 执行总复盘放在 H3 入口阶段；各阶段引用它时沿实际关系跳转。H3 条件中继、第十讲的接收者前视、训练目标、查新边界及第十一讲的方法收束均归 H3。第十、十一讲共用门户接收者前视入口，原始来源逐份保留。完整双模型讲义在中间，并指向各自的整模型讲解。早期文献矩阵已补入 Wan/H3 的跨模型对照，也在中间保留双侧连接。

中间的六个机制问题各有 Wan、H3 端点和具体对照说明。九份共用讲义也各自保存两侧端点。这些线表示阅读与机制对照；模型执行依赖由各侧讲义中的实际算子和状态版本说明。

## 摘要保留会改变推论的差异

Wan 的视频自注意力之后才读取外部文本 K/V，文本表在视频主干中保持只读。H3 的条件与媒体在同一次联合读取中相遇，条件隐藏行可以在下一层继续传递媒体消息。两者的 FFN 都在当前行处理新状态，行间传播继续经过后续注意力。

跨采样步延续的是目标 latent 及实际求解器需要的历史。H3 主干的条件隐藏状态在下一次前向从条件入口重建。模型层栈、媒体时间、去噪调用与解码分块各自保留身份。上述摘要依据 [完整楼层图](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/07_WAN_H3_COMPLETE_TOWERS.md)和 [H3 执行复盘](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/05G_H3_EXECUTION_MECHANISM_REVIEW.md)。

第十讲的执行恒等式与 CPU 合成见证保持在其适用范围内；真实 H3 的成片、训练收益和 GPU 时间仍由原文登记为待测。[接收者前视](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/10_H3_CAUSAL_RECEIVER_SPARSITY.md)

第十一讲进一步区分纯布局、整块共同选边、来源池化与坐标或角色误用。它用精确置换关系与数学反例排除“跨模态分块普遍有害”的概括；纯模态块也可能发生相位抵消或路由冲突。查新后保留的研究问题是未来教师来源如何按需取得、约束哪个读取接口、付出多少完整成本。[方法收束与模态几何](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md)

FFNDS main 已另行整理为 wide8192 与 J11 的方法和成片证据，当前固定提交为 [9a282134](https://github.com/Qesire/FFNDS/tree/9a282134fc7963ffafc2f7dc63f7061b28323ec7)。它与讲义分支已经分叉。新树的机制摘要依据讲义分支；若引用当前性能或质量结论，应进入 main 的 [28 节点计算图与实验注释](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/docs/method/COMPUTATION_GRAPH.md)，并保留该证据提交。

## 路径与派生数据

`schema` 保持 `seethetruth-research-tree-v1`，以 `revision: 2` 标记本轮扩展。`trees`、`band.compare`、`band.shared` 与 `band.spectrum` 保持原入口。新增字段如下。

| 字段 | 含义 |
| --- | --- |
| `stage.stageKey` | 两棵树共用的六阶段坐标 |
| `node.summary` | 从源讲义提炼的机制摘要 |
| `node.scope`、`models` | 经核对的模型归属 |
| `node.portalPath` | 相对于门户 base 的真实阅读路径；H3 几何与注意力可直达细节页 |
| `node.source` | 当前源文件的提交、仓库路径与 blob SHA |
| `band.compare[].wan/h3` | 双侧具体讲义端点和对照说明 |
| `band.shared[].connections` | 两侧端点、关系类型和连接依据 |

相对链接按源文件在仓库中的完整路径解析。`../../tools/ffnds_fourstep/README.md` 继续指向该实现说明；它不再因为同名被当作学习树 README。已有深层资料保留完整锚点，源代码与实验文件继续链接到固定提交。

从 FFNDS Git checkout 生成时，脚本核对目标提交的文件 blob。Git-free 快照在仓库根目录提供 `source-manifest.json`，内含 `repository`、`commit`、`files[{path,sha}]`；脚本逐文件核对后才生成。仓库保存的派生数据不嵌入临时工作目录。

```sh
node portal/scripts/build-research-tree.cjs --write --tree /path/to/FFNDS/research/learning_tree --source-commit d8cd237a5157d7c4b5b74d5e9c43af4b14424271
node portal/scripts/build-research-tree.cjs --check
node --test portal/tests/research-tree-source.test.js portal/tests/research-atlas.test.js
```

设置 `FFNDS_TREE` 后，最后一条测试还会重新派生并比较数据，再修改一份临时源副本，验证内容漂移能被识别。普通数据合同覆盖六阶段对齐、模型归属、双侧端点、重复讲义、内部链接与细节页路径。图数据合同另行检查全部 40 份来源从模型根可达、每份材料在正确模型与阶段的主题卡出现、中间桥保留源说明、第十/十一讲内部入口、深层路由以及阶段缺失时的错误。构建前测试不依赖 dist。界面缩放、布局与键盘交互由浏览器验收另行记录。
