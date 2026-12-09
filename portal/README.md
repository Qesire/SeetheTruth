# SeetheTruth 研究门户

从论文出发查阅前置概念、推导机制，再用原生数值实验检查推导。

## 本地运行

在仓库根目录使用 Node 22.12+ 和 Python 3：

```sh
npm ci --prefix portal
npm run build --prefix portal
python -m http.server 8765 --bind 127.0.0.1
```

从 [本地门户](http://127.0.0.1:8765/portal/dist/) 打开 FlashAttention。构建输出在 `portal/dist/`。从仓库根目录启动静态服务器，门户即可深链接到同源的原生论文实验台。

FlashAttention 阅读页使用 KaTeX 呈现在线归约推导。背景抽屉取用同一概念目录。微实验记录实际执行结果，允许改变块长、放大分数、复跑及重置。每个前缀独立调用原生运行时，整行参考检查最后的输出。实验台链接在新标签页打开相同方法。快照和当前输入交接仍在路线图中。

## 验证与维护

```sh
node portal/scripts/build.cjs --check
node --test portal/tests/online-attention.test.js
python -m pip install playwright==1.55.0
python -m playwright install chromium
python portal/tests/browser_reader.py
```

知识索引与详情页共享 [知识种子](knowledge/seed.json) 和由运行时生成的 [构建索引](scripts/build.cjs)。机器可读版本随门户生成于 `portal/dist/catalog.json`。单独运行 P0 构建器会输出静态目录至 `portal/dist-directory/`。

- [发展规划](../docs/research-portal-roadmap.md)
- [知识合同](knowledge/README.md)
- [论文作者 Skill](skills/interactive-paper-authoring/SKILL.md)
