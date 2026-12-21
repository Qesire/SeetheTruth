# 图谱的讲义来源

`atlas/` 保存 [Qesire/FFNDS 的固定讲义快照](https://github.com/Qesire/FFNDS/tree/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree)中登记到双根图谱的 40 份 Markdown。每篇在 `knowledge/research-tree.json` 里都能查到文件名、来源提交和 Git blob。这里保留原始字节，禁用 Git 的换行转换。这样操作与讲义的对应行号在 Windows 和 Linux 上相同。

更新时先复核上游版本和来源登记，再逐篇核对 `src/lib/atlas-cues.js` 的段落起点、`atlas-lessons.js` 的导读范围和 `atlas-lectures.js` 的操作引用。构建会逐一校验原文件，任何字节不同都会中止。12 篇结构推导沿用 `src/notes/atlas-*.mdx`，由同一阅读器排版。

阅读器在构建时处理公式、表格、折叠证明和图中的因果关系。为保留原始行号，手稿中的数学写法由 `atlas-manuscript.js`、`atlas-reading-blocks.js` 和 `atlas-typesetting.js` 在生成阅读页时调整。例如，Wan 输出头的长公式先用局部记号表示时间调制后的特征，再展开投影和网格还原。读者可从底部的原文链接逐行核对。发布的网页只在打开某一篇时获取排好的正文。

在仓库根目录执行 `node --test portal/tests/atlas-volumes.test.js` 检查来源、公式、段落地址与两个模型的操作对应。
