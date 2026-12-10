# SeetheTruth 研究门户

从论文出发查阅前置概念、推导机制，再用原生数值实验检查推导。

## 本地运行

在仓库根目录使用 Node 22.12+ 和 Python 3：

```sh
npm ci --prefix portal
npm run build --prefix portal
python -m http.server 8765 --bind 127.0.0.1
```

[本地门户](http://127.0.0.1:8765/portal/dist/) 按研究航道和横切机理组织入口。浏览器在首页显示最近阅读和待补齐的前置概念。打开概念会记录「已查阅」，掌握程度由读者手动标记。

FlashAttention L2 草稿包含在线归约推导、分块实验、整行参考和复跑。LoRA、PagedAttention 与 RoFormer 提供 L1 精读。Log-Sum-Exp、Softmax、RoPE 与 SVD 抽屉按需运行 3–5 个节点的原生计算图，并能把通过复跑的参数和图交给可编辑的 Learning Studio。SVD 实验重构给定分解并比较截断误差。

## 关联本地实验

在论文标题下打开「本地记录」，或从仪器室选择论文。导入支持的 JSON 后，记录按论文保存在浏览器。导出的论文记录可在另一浏览器恢复到同一论文。导出原始 JSON 可交回采集工具。

- **模型采集**使用 `scripts/capture_model_trace.py` 的格式，显示模型修订、模块、权重和梯度统计。来源声明随文件保留。
- **Profiler 记录**使用 `telemetry_capture.py` 的格式，分别显示算子自身 CPU 时间和设备时间。合成记录继续标为合成。
- **原生观测快照**由工作台或专项实验导出。门户先按源引擎复跑，包含状态轨迹时在原有状态显微镜中打开。

marimo 笔记本可以调用已有采集器，再把生成的 JSON 关联到论文。尚未转换的 TorchLens 原始结果仍在 TorchLens 查看。作者也可在本地终端生成同一格式的论文记录：

```sh
node portal/scripts/pack-paper-record.mjs --paper paper:paged-attention --input kv-snapshot.json --output paged-attention-evidence.json
```

### 采集注意力 GPU 记录

在仓库根目录用支持 CUDA 的 PyTorch 2.8 运行。命令会在新目录保存两份可导入的 Profiler JSON，以及含输入条件、误差和文件指纹的比较报告。指定 `--fused flash` 可采集 PyTorch 的 FlashAttention 后端，需要当前构建提供该内核。

```sh
python -m scripts.capture_attention_profile --fused cudnn --out-dir sdpa-profile
```

构建结果位于 `portal/dist/`。从仓库根目录启动静态服务器即可使用同源的原生工作台。

## 验证与维护

```sh
node portal/scripts/build.cjs --check
node --test portal/tests/online-attention.test.js portal/tests/concept-experiments.test.js portal/tests/paper-evidence.test.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python portal/tests/browser_reader.py
python portal/tests/browser_paper_evidence.py
```

知识索引与详情页共享 [知识种子](knowledge/seed.json) 和由运行时生成的 [构建索引](scripts/build.cjs)。机器可读版本随门户生成于 `portal/dist/catalog.json`。单独运行 P0 构建器会输出静态目录至 `portal/dist-directory/`。

- [发展规划](../docs/research-portal-roadmap.md)
- [知识合同](knowledge/README.md)
- [论文作者 Skill](skills/interactive-paper-authoring/SKILL.md)
