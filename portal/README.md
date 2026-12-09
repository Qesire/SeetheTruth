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

仪器室提供独立工具和任务卡。TorchLens 与 marimo 用于本地采集与实验复核，现有查看器接受 SeetheTruth 支持的记录格式。论文资产包导入、外部 trace 适配和 L3 实测案例仍在路线图中。

构建结果位于 `portal/dist/`。从仓库根目录启动静态服务器即可使用同源的原生工作台。

## 验证与维护

```sh
node portal/scripts/build.cjs --check
node --test portal/tests/online-attention.test.js portal/tests/concept-experiments.test.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python portal/tests/browser_reader.py
```

知识索引与详情页共享 [知识种子](knowledge/seed.json) 和由运行时生成的 [构建索引](scripts/build.cjs)。机器可读版本随门户生成于 `portal/dist/catalog.json`。单独运行 P0 构建器会输出静态目录至 `portal/dist-directory/`。

- [发展规划](../docs/research-portal-roadmap.md)
- [知识合同](knowledge/README.md)
- [论文作者 Skill](skills/interactive-paper-authoring/SKILL.md)
