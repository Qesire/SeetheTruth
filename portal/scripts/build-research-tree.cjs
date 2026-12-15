#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

const PORTAL = path.resolve(__dirname, '..');
const SEED_FILE = path.join(PORTAL, 'knowledge', 'seed.json');
const OUT_FILE = path.join(PORTAL, 'knowledge', 'research-tree.json');
const REPO_URL = 'https://github.com/Qesire/FFNDS';
const BRANCH = 'research/wan-learning-tree';
const TREE_PATH = 'research/learning_tree';
const SCHEMA = 'seethetruth-research-tree-v1';

const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name) => {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
};
// A caller may bind a verified, Git-free snapshot to its exact remote commit.
// Without this option, keep resolving the source commit from the local Git tree.
const SOURCE_COMMIT = option('--source-commit');

const PORTAL_LINKS = {
  '01_INPUT_BRANCHES.md': 'question:wan-information-flow',
  '02_FLOW_MATCHING_AND_SAMPLING.md': 'question:wan-information-flow',
  '03_INFORMATION_DEPENDENCY.md': 'question:wan-information-flow',
  '04_SELF_ATTENTION.md': 'question:wan-self-attention',
  '04_SELF_ATTENTION_LAB.md': 'question:wan-self-attention',
  '05_CROSS_ATTENTION.md': 'question:wan-cross-attention',
  '05_CROSS_ATTENTION_LAB.md': 'question:wan-cross-attention',
  '06_FFN.md': 'question:wan-ffn',
  '06_FFN_LAB.md': 'question:wan-ffn',
  '07A_WAN_WHOLE_MODEL.md': 'question:wan-model-tower',
  '08B_WAN_WHOLE_SYSTEM.md': 'question:wan-h3-research-spectrum',
  '02B_H3_INPUT_AND_LOOP.md': 'question:h3-input-loop',
  '05B_H3_SINGLE_STREAM.md': 'question:h3-single-stream',
  '05C_H3_SPARSE_ROPE_TRANSFER.md': 'question:multimodal-diffusion-blocks',
  '06B_H3_FFN.md': 'question:h3-ffn',
  '07B_H3_WHOLE_MODEL.md': 'question:h3-model-tower',
  '08A_H3_CAUSAL_LIFECYCLE.md': 'question:wan-h3-research-spectrum',
  '06C_FFN_INTERVENTIONS.md': 'question:ffn-interventions',
  '07_WAN_H3_COMPLETE_TOWERS.md': 'question:wan-h3-tower',
  '08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md': 'question:wan-h3-research-spectrum',
  '08C_LITERATURE_AUDIT.md': 'question:wan-h3-literature-audit',
  '08D_CONDITIONAL_RELAY.md': 'question:wan-h3-research-spectrum',
  '08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md': 'question:wan-h3-research-spectrum',
  '09_CONSTRUCTIVE_PHASE_RECOVERY.md': 'question:wan-h3-phase-recovery',
  '09A_CONSTRUCTION_LITERATURE.md': 'question:wan-h3-phase-recovery',
  '09B_FULL_SPECTRUM_SOLUTIONS.md': 'question:wan-h3-phase-recovery',
  '10_H3_CAUSAL_RECEIVER_SPARSITY.md': 'question:h3-receiver-lookahead',
  '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md': 'question:h3-receiver-lookahead',
  '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md': 'question:h3-receiver-lookahead',
  '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md': 'question:h3-receiver-lookahead',
  'PORTAL_REVIEW.md': 'question:wan-information-flow',
};

function resolveTreeDir() {
  const candidates = [option('--tree'), process.env.FFNDS_TREE];
  if (fs.existsSync(OUT_FILE)) {
    try {
      const previous = JSON.parse(fs.readFileSync(OUT_FILE, 'utf8'));
      if (previous.source && previous.source.tree) candidates.push(previous.source.tree);
    } catch {
      // 派生文件损坏时不复用其中的路径
    }
  }
  for (const candidate of candidates.filter(Boolean)) {
    if (fs.existsSync(path.join(candidate, 'README.md'))) return path.resolve(candidate);
  }
  return null;
}

function splitRow(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
}

function cellInfo(cell) {
  const links = [];
  const text = cell
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) => {
      links.push({ label: label.trim(), href: href.trim() });
      return label;
    })
    .replace(/\*\*/g, '')
    .trim();
  return { text, links };
}

function parseTables(markdown) {
  const lines = markdown.split(/\r?\n/);
  const tables = [];
  for (let index = 0; index < lines.length; index += 1) {
    if (!lines[index].trim().startsWith('|')) continue;
    const block = [];
    while (index < lines.length && lines[index].trim().startsWith('|')) block.push(lines[index++]);
    const rows = block.map(splitRow);
    if (rows.length < 3 || !rows[1].every((cell) => /^:?-{2,}:?$/.test(cell))) continue;
    tables.push({ header: rows[0], rows: rows.slice(2) });
  }
  return tables;
}

function tableByHeader(tables, first, second) {
  return tables.find((table) => table.header[0] === first && table.header.includes(second));
}

function fileFromHref(href) {
  const target = href.split('#')[0];
  return /^[0-9A-Za-z_.-]+\.md$/.test(target) ? target : null;
}

function kindOf(file) {
  if (/_LAB\.md$/i.test(file)) return '实验附录';
  if (/^MECHANISM_REVIEW/i.test(file)) return '阶段回顾';
  if (/LITERATURE|AUDIT/i.test(file)) return '文献清查';
  if (/^RESEARCH_/i.test(file)) return '研究队列';
  if (/^PORTAL_REVIEW/i.test(file)) return '门户回顾';
  if (/COMPLETE_TOWERS|WHOLE_MODEL|WHOLE_SYSTEM/i.test(file)) return '全模型';
  if (/INTERVENTIONS/i.test(file)) return '对照实验';
  if (/SPECTRUM|SOLUTIONS|PRIORITY/i.test(file)) return '研究谱';
  if (/PHASE_RECOVERY|CONSTRUCTION/i.test(file)) return '构造解法';
  return '讲义';
}

function sourceHref(file) {
  return `${REPO_URL}/blob/${SOURCE_COMMIT || BRANCH}/${TREE_PATH}/${file}`;
}

function extractLinks(markdown) {
  const links = [];
  const pattern = /\[([^\]]+)\]\(([^)\s]+)\)/g;
  let match;
  while ((match = pattern.exec(markdown))) links.push({ label: match[1].trim(), href: match[2].trim() });
  return links;
}

function firstHeading(markdown) {
  const line = markdown.split(/\r?\n/).find((entry) => entry.startsWith('# '));
  return line ? line.slice(2).trim() : '';
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function buildNode(dir, file, context) {
  const markdown = fs.readFileSync(path.join(dir, file), 'utf8');
  const entry = context.entries.get(file);
  const links = extractLinks(markdown);
  const internal = [];
  const evidence = [];
  const external = [];
  for (const link of links) {
    if (/^https?:/i.test(link.href)) {
      if (external.length < 12) external.push(link);
      continue;
    }
    const target = link.href.split('#')[0];
    if (!target) continue;
    if (/\.md$/i.test(target)) {
      const name = path.basename(target);
      if (name !== file && context.files.has(name)) internal.push({ file: name, title: link.label });
      continue;
    }
    if (/\.(json|py)$/i.test(target)) {
      const resolved = path.join(dir, path.dirname(link.href.split('#')[0]), path.basename(target));
      if (fs.existsSync(resolved)) {
        const relative = path.relative(dir, resolved).split(path.sep).join('/');
        evidence.push({ label: link.label, file: relative, href: sourceHref(relative) });
      }
    }
  }
  return {
    id: file.replace(/\.md$/, ''),
    file,
    title: (entry && entry.label) || firstHeading(markdown) || file,
    kind: kindOf(file),
    href: sourceHref(file),
    portal: PORTAL_LINKS[file] ?? null,
    fix: entry ? entry.fix : '',
    earliest: entry ? entry.earliest : '',
    internal: dedupe(internal, (item) => item.file),
    evidence: dedupe(evidence, (item) => item.file),
    external: dedupe(external, (item) => item.href),
  };
}

function dedupe(items, keyOf) {
  const seen = new Set();
  return items.filter((item) => {
    const key = keyOf(item);
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function buildResearchTree(dir) {
  const readme = fs.readFileSync(path.join(dir, 'README.md'), 'utf8');
  const tables = parseTables(readme);
  const trunkTable = tableByHeader(tables, '顺序', '节点');
  const siteTable = tableByHeader(tables, '所在范围', '机制阶段');
  const compareTable = tableByHeader(tables, '想弄清的行为', 'Wan2.2 I2V A14B');
  const entryTable = tableByHeader(tables, '停下来的地方', '固定什么，改变什么');
  if (!trunkTable || !siteTable || !compareTable || !entryTable) {
    throw new Error('README 缺少主干、位点、对照或入口表格，无法派生研究树');
  }

  const files = new Set(fs.readdirSync(dir).filter((name) => name.endsWith('.md')));
  const entries = new Map();
  for (const row of entryTable.rows) {
    const first = cellInfo(row[0]);
    const fix = cellInfo(row[1] ?? '').text;
    const earliest = cellInfo(row[2] ?? '').text;
    for (const link of first.links) {
      const file = fileFromHref(link.href);
      if (file && !entries.has(file)) entries.set(file, { label: link.label, fix, earliest });
    }
  }

  const trunkFiles = new Set();
  const siteFiles = new Set();
  for (const row of trunkTable.rows) for (const link of cellInfo(row[2] ?? '').links) {
    const file = fileFromHref(link.href);
    if (file) trunkFiles.add(file);
  }
  for (const row of siteTable.rows) for (const link of cellInfo(row[2] ?? '').links) {
    const file = fileFromHref(link.href);
    if (file) siteFiles.add(file);
  }

  const modelOf = (file) => {
    const upper = file.toUpperCase();
    const hasH3 = upper.includes('H3');
    const hasWan = upper.includes('WAN');
    if (hasH3 && hasWan) return 'shared';
    if (hasH3) return 'h3';
    if (hasWan) return 'wan';
    if (trunkFiles.has(file) && !siteFiles.has(file)) return 'wan';
    if (siteFiles.has(file) && !trunkFiles.has(file)) return 'h3';
    if (/^0[1-6]_/.test(file)) return 'wan';
    return 'shared';
  };

  const context = { files, entries };
  const nodes = new Map();
  const nodeFor = (file) => {
    if (!nodes.has(file)) nodes.set(file, buildNode(dir, file, context));
    return nodes.get(file);
  };
  const stageNodes = (cell, model) => {
    const seen = new Set();
    return cell.links
      .map((link) => fileFromHref(link.href))
      .filter((file) => file && files.has(file) && !seen.has(file) && seen.add(file))
      .filter((file) => modelOf(file) === model || modelOf(file) === 'shared')
      .map(nodeFor);
  };

  const wanStages = trunkTable.rows.map((row) => {
    const order = cellInfo(row[0]).text;
    const title = cellInfo(row[1]).text;
    const lecture = cellInfo(row[2] ?? '');
    const branch = cellInfo(row[3] ?? '');
    const research = branch.text.split('/').map((item) => item.trim()).filter((item) => /^[RG]\d+[a-z]?$/i.test(item));
    return {
      id: `wan-${order}`,
      order,
      title,
      detail: lecture.text,
      nodes: stageNodes(lecture, 'wan'),
      research,
      researchNote: research.length ? '' : branch.text,
    };
  });

  const h3Stages = siteTable.rows.map((row, index) => {
    const scope = cellInfo(row[0]).text;
    const detail = cellInfo(row[1] ?? '').text;
    const lecture = cellInfo(row[2] ?? '');
    return {
      id: `h3-site-${index + 1}`,
      order: `H${index + 1}`,
      title: scope,
      detail,
      nodes: stageNodes(lecture, 'h3'),
      research: [],
      researchNote: '',
    };
  });

  const placed = new Set([...wanStages, ...h3Stages].flatMap((stage) => stage.nodes.map((node) => node.file)));
  const byModel = { wan: [], h3: [], shared: [] };
  for (const file of [...files].sort()) {
    if (file === 'README.md' || placed.has(file)) continue;
    byModel[modelOf(file)].push(nodeFor(file));
  }

  const spectrum = readJson(path.join(dir, 'assets', 'research_spectrum', 'model-research-spectrum.json'));
  const causal = readJson(path.join(dir, 'assets', 'research_spectrum', 'h3-causal-opportunities.json'));

  const compare = compareTable.rows.map((row, index) => {
    const side = (cell) => {
      const info = cellInfo(cell ?? '');
      const file = info.links.map((link) => fileFromHref(link.href)).find(Boolean) || null;
      return { text: info.text, file, href: file ? sourceHref(file) : null };
    };
    return { id: `compare-${index + 1}`, question: cellInfo(row[0]).text, wan: side(row[1]), h3: side(row[2]) };
  });

  let commit = SOURCE_COMMIT || '';
  if (!SOURCE_COMMIT) {
    try {
      commit = execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8', timeout: 10000 }).trim();
    } catch {
      commit = '';
    }
  }

  return {
    schema: SCHEMA,
    generatedAt: new Date().toISOString(),
    source: { repo: REPO_URL, branch: BRANCH, path: TREE_PATH, commit, tree: dir },
    root: {
      title: '按真实计算流程拆解两座模型',
      summary: '同一辆红车与同一盏路灯：沿执行顺序自上而下拆解，每个节点向外挂到门户讲义、知识库关系与证据文件。',
    },
    trees: [
      {
        id: 'wan',
        title: 'Wan2.2 I2V A14B',
        summary: '学习主线按输入、采样、入口、块、注意力、前馈写回、全层栈的顺序推进。',
        stages: wanStages,
        extra: byModel.wan,
        research: [],
      },
      {
        id: 'h3',
        title: 'MiniMax-H3-Base-FL2VA',
        summary: '按执行位点阅读：请求准备、每层前向、可选插入、联合核读出、层间与步间传播。',
        stages: h3Stages,
        extra: byModel.h3,
        research: causal.opportunities.map((item) => ({
          id: item.id,
          title: item.title,
          detail: item.site,
          status: item.status,
          mechanism: item.mechanism,
        })),
      },
    ],
    band: {
      compare,
      shared: byModel.shared,
      spectrum: {
        portal: 'question:wan-h3-research-spectrum',
        stages: spectrum.stages.map((stage) => ({
          id: stage.id,
          name: stage.name,
          question: stage.question,
          opportunities: spectrum.opportunities
            .filter((item) => item.stage === stage.id)
            .map((item) => ({ id: item.id, title: item.title, models: item.models, kind: item.kind, status: item.status })),
        })),
      },
    },
  };
}

function validate(tree, seed) {
  const problems = [];
  const ids = new Set(seed.nodes.map((node) => node.id));
  const visit = (node, seen) => {
    if (!node.file || !node.title || !node.href) problems.push(`节点字段缺失：${JSON.stringify(node).slice(0, 60)}`);
    if (seen.has(node.file)) problems.push(`同一阶段内节点重复：${node.file}`);
    seen.add(node.file);
    if (node.portal && !ids.has(node.portal)) problems.push(`门户条目不存在：${node.portal}`);
  };
  for (const treeEntry of tree.trees) {
    for (const stage of treeEntry.stages) {
      if (!stage.nodes.length) problems.push(`阶段没有节点：${stage.id}`);
      const seen = new Set();
      stage.nodes.forEach((node) => visit(node, seen));
    }
    const seen = new Set();
    treeEntry.extra.forEach((node) => visit(node, seen));
  }
  const sharedSeen = new Set();
  tree.band.shared.forEach((node) => visit(node, sharedSeen));
  if (!tree.band.compare.length) problems.push('缺少同场景对照行');
  if (!tree.band.spectrum.stages.length) problems.push('缺少机会谱阶段');
  if (tree.schema !== SCHEMA) problems.push(`schema 不匹配：${tree.schema}`);
  return problems;
}

function main() {
  if (flag('--source-commit') && !/^[a-f\d]{40}$/i.test(SOURCE_COMMIT || '')) {
    console.error('--source-commit 必须是已核查快照对应的完整 40 位 Git commit SHA');
    process.exit(1);
  }
  const seed = readJson(SEED_FILE);
  const dir = resolveTreeDir();

  if (flag('--check')) {
    if (!fs.existsSync(OUT_FILE)) {
      console.error('缺少 portal/knowledge/research-tree.json');
      process.exit(1);
    }
    const current = readJson(OUT_FILE);
    const problems = validate(current, seed);
    if (dir) {
      const fresh = buildResearchTree(dir);
      const strip = (value) => JSON.stringify({ ...value, generatedAt: '', source: { ...value.source, tree: '' } });
      if (strip(fresh) !== strip(current)) problems.push('派生文件与 FFNDS 源目录不一致，请运行 --write');
    }
    if (problems.length) {
      problems.forEach((problem) => console.error(`✗ ${problem}`));
      process.exit(1);
    }
    console.log(`✓ 研究树数据一致（${current.trees.length} 棵树，${current.band.shared.length} 个共用节点）`);
    return;
  }

  if (!flag('--write')) {
    console.error('用法：node scripts/build-research-tree.cjs (--write | --check) [--tree <FFNDS learning_tree 目录>] [--source-commit <完整 commit SHA>]');
    process.exit(1);
  }
  if (!dir) {
    console.error('未找到 FFNDS learning_tree 目录：请用 --tree 指定，或设置 FFNDS_TREE');
    process.exit(1);
  }

  const tree = buildResearchTree(dir);
  const problems = validate(tree, seed);
  if (problems.length) {
    problems.forEach((problem) => console.error(`✗ ${problem}`));
    process.exit(1);
  }
  fs.writeFileSync(OUT_FILE, `${JSON.stringify(tree, null, 2)}\n`);
  const count = tree.trees.reduce((total, entry) => total + entry.stages.reduce((sum, stage) => sum + stage.nodes.length, 0) + entry.extra.length, 0);
  console.log(`✓ 已写入 portal/knowledge/research-tree.json（${count} 个节点，对照 ${tree.band.compare.length} 行，机会谱 ${tree.band.spectrum.stages.length} 阶段）`);
}

main();
