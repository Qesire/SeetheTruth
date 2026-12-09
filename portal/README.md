# SeetheTruth Research Portal

个人 AI 科研认知门户：助理解、补背景、拓见解。

## 开始使用

在仓库根目录运行 Node 22：

```sh
node portal/scripts/build.cjs
python -m http.server 8765
```

打开 http://localhost:8765/portal/dist/index.html 。首页展示论文、概念、机制、原生实验、外部仪器和研究问题，提供关系跳转与真实资产目录。构建同时生成 portal/dist/catalog.json，供作者 Agent 检索。

```sh
node portal/scripts/build.cjs --check
```

检查种子 ID、关系目标、类型、原生专项动作、课程与算子知识入口。以运行结果记录本次基线。

## 开发入口

| 文件 | 职责 |
|---|---|
| [发展规划](../docs/research-portal-roadmap.md) | 功能架构、P0–P5、P1 实施顺序 |
| [AGENTS.md](AGENTS.md) | 正向工作准则、资产复用、交付 |
| [知识种子](knowledge/seed.json) | 实际论文、概念、机制、实验、仪器与问题 |
| [知识合同](knowledge/README.md) | 对象字段、关系语义、证据与阅读状态 |
| [构建器](scripts/build.cjs) | 资产索引、关系验证和静态导航 |
| [作者 Skill](skills/interactive-paper-authoring/SKILL.md) | 论文入库、知识匹配、背景补齐与研究延伸 |

当前 P0 使用标准库静态目录验证数据层。P1 采用 Astro + MDX 实现阅读器、背景抽屉、微实验与工作台交接，并沿用相同知识 ID 和索引。原有 learn.html、教学实验与 Android 产品继续由现有运行时维护。私有记录使用 portal/private/，生成物位于 portal/dist/。
