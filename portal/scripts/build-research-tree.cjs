#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { execFileSync } = require('node:child_process');

const PORTAL = path.resolve(__dirname, '..');
const SEED_FILE = path.join(PORTAL, 'knowledge', 'seed.json');
const OUT_FILE = path.join(PORTAL, 'knowledge', 'research-tree.json');
const REPO_URL = 'https://github.com/Qesire/FFNDS';
const BRANCH = 'research/wan-learning-tree';
const TREE_PATH = 'research/learning_tree';
const SCHEMA = 'seethetruth-research-tree-v1';
const STAGE_KEYS = ['encode', 'entry', 'attention', 'write', 'loop', 'decode'];

const args = process.argv.slice(2);
const flag = (name) => args.includes(name);
const option = (name) => {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
};

// These are reading locations for the existing portal, not a second lesson registry.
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
  '05D_H3_FUNCTIONAL_SPARSE_METHOD.md': 'question:multimodal-diffusion-blocks',
  '05E_H3_NATIVE_BORDER_COMPLETION.md': 'question:multimodal-diffusion-blocks',
  '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md': 'question:multimodal-diffusion-blocks',
  '05G_H3_EXECUTION_MECHANISM_REVIEW.md': 'question:multimodal-diffusion-blocks',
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
  'MECHANISM_REVIEW.md': 'question:wan-information-flow',
  'PORTAL_REVIEW.md': 'question:wan-information-flow',
};

const PORTAL_PATHS = {
  '05C_H3_SPARSE_ROPE_TRANSFER.md': 'questions/multimodal-diffusion-blocks/attention/',
  '05D_H3_FUNCTIONAL_SPARSE_METHOD.md': 'questions/multimodal-diffusion-blocks/attention/',
  '05E_H3_NATIVE_BORDER_COMPLETION.md': 'questions/multimodal-diffusion-blocks/attention/',
  '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md': 'questions/multimodal-diffusion-blocks/geometry/',
};

// Model ownership and the mechanism a source explains are reviewed explicitly.
// Chapter order remains in the source README; the atlas aligns execution stages.
// A source occurs once, even when later stages cite it again.
const FILE_META = {
  '01_INPUT_BRANCHES.md': ['wan', 'encode', '首帧、文字与噪声分别进入模型', '首帧经 VAE 与掩码形成固定条件；UMT5 编码文字，目标视频 latent 随采样更新。'],
  'PORTAL_REVIEW.md': ['wan', 'encode', '固定条件与每步状态各从哪里来', '用同一张红车照片区分请求条件、本步噪声状态和时间调制的依赖。'],
  '03_INFORMATION_DEPENDENCY.md': ['wan', 'entry', '按状态版本辨认输入与时间调制', '归一化读取当前视频行；时间决定调制与门控。固定当前 latent 后，首层自注意力尚未读取本次文字。'],
  'MECHANISM_REVIEW.md': ['wan', 'entry', '把前三讲接回实际算子', '从输入拼接与投影走到归一化、时间调制和写回边界，保留阶段性的公式与成本核算。'],
  '04_SELF_ATTENTION.md': ['wan', 'attention', '视频位置怎样跨帧交换信息', 'Q/K 在完整宽度上归一化后分头并应用原 RoPE；读取其他位置的 Value，再经投影与门控写回。'],
  '04_SELF_ATTENTION_LAB.md': ['wan', 'attention', '核对跨位置读取的数值边界', '用合成张量分别观察归一化、位置旋转与门控，定位改动最早能影响哪一行。'],
  '05_CROSS_ATTENTION.md': ['wan', 'attention', '当前视频怎样读取拍摄指令', '视频先完成自注意力写回，再以新 Query 读取外部文本 K/V；本层计算保持文本表原样。'],
  '05_CROSS_ATTENTION_LAB.md': ['wan', 'attention', '分开文本表与当前文本响应', '固定文本 K/V 并改变视频 Query，检验可复用的来源与随当前状态变化的输出。'],
  'LITERATURE_AUDIT_20261211.md': ['wan', 'attention', '回溯输入与注意力的早期文献核查', '保留 12 月 11 日的模型、算子和证据边界；整模型优先级由后续研究谱继续更新。'],
  '06_FFN.md': ['wan', 'write', '同样的文字更新为何产生不同反应', 'FFN 逐行处理交叉注意力写回后的状态；相同新增消息作用于不同旧状态时，输出可以不同。'],
  '06_FFN_LAB.md': ['wan', 'write', '前馈近似怎样改变相邻位置', '用合成对照拆开共同偏移与差分误差，并把量化、逐位置锚点和在线观测放在各自边界。'],
  '02_FLOW_MATCHING_AND_SAMPLING.md': ['wan', 'loop', '速度预测怎样进入下一步视频', '采样器更新目标 latent；下一次前向重建隐藏状态，并按噪声阶段选用高噪或低噪专家。'],
  '08B_WAN_WHOLE_SYSTEM.md': ['wan', 'loop', '把条件、专家与缓存接成完整闭环', '按真实消费者区分固定文本 K/V、当前响应和跨步历史，沿输出头与采样器核算影响范围。'],
  'RESEARCH_OPPORTUNITIES.md': ['wan', 'loop', '从已解析的依赖长出研究分支', 'R01–R10 保留输入、调制、注意力与跨步复用的原始推导，供整模型研究谱回溯。'],
  'RESEARCH_PRIORITY_QUEUE.md': ['wan', 'loop', '保留阶段性研究排序的依据', '12 月 12 日按优化潜力、计算覆盖和拥挤程度排序；后续整模型与 H3 构造另有更新。'],
  '07A_WAN_WHOLE_MODEL.md': ['wan', 'decode', '从两套四十层专家走到视频解码', '每次前向走过选中专家的 40 个块；输出经采样成为 16 通道 latent，最后由视频 VAE 解码。'],

  '02B_H3_INPUT_AND_LOOP.md': ['h3', 'encode', '图文条件与音画目标怎样进入 H3', 'Qwen3-VL 与条件 VAE 准备参考信息；目标音频和视频从各自噪声状态开始生成。'],
  '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md': ['h3', 'entry', '让原坐标、角色与执行布局同行', '视频网格、声道、条件角色和物理地址分别记录；可逆重排保留原位置，内容近似另有成立条件。'],
  '05G_H3_EXECUTION_MECHANISM_REVIEW.md': ['h3', 'entry', '沿一次请求找到每个改写边界', '从原 token 经投影、时间调制与原 RoPE 走到联合读出，分清路由摘要与实际替代计算。'],
  '05B_H3_SINGLE_STREAM.md': ['h3', 'attention', '音画与条件怎样在同一层相遇', '所有 Query 读取同一份层入口的 K/V；条件、声音和视频共同归一化，条件隐藏行也会更新。'],
  '05C_H3_SPARSE_ROPE_TRANSFER.md': ['h3', 'attention', '删去视频边怎样改变模态份额', '保留跨模态 logits 时，共同分母仍随 VV 支持改变；恢复分别追踪来源质量、内容与相位。'],
  '05E_H3_NATIVE_BORDER_COMPLETION.md': ['h3', 'attention', '利用已有跨模态读取构造视频基底', '从原 Q/K 的跨模态行列构造候选基底，再把精算修正放回同一分子与分母。'],
  '06B_H3_FFN.md': ['h3', 'write', '当前视频更新何时能被声音读取', 'WO 与门控之后，SwiGLU 继续逐行写回；新的视频状态成为下一层可读取的来源。'],
  '05D_H3_FUNCTIONAL_SPARSE_METHOD.md': ['h3', 'write', '沿后续读者观察稀疏的功能后果', '比较当前输出与源模态扰动的有向响应，追踪变化经过门控、FFN 和后续联合读取的路径。'],
  '08D_CONDITIONAL_RELAY.md': ['h3', 'write', '条件隐藏行怎样承担层间中继', '媒体先改变条件行，再经下一层条件 K/V 影响媒体；深度方向的中继状态在下一次去噪入口重建。'],
  '10_H3_CAUSAL_RECEIVER_SPARSITY.md': ['h3', 'write', '用真实下一层读者观察当前稀疏', '仅近似 VV 时先完成受保护行；局部补齐视频 Query，经原 FFN 后以来源增量更新下一层 Z/U。'],
  '10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md': ['h3', 'write', '把可查询的来源贡献变成训练目标', '正权接收者能量以完整读取为极小点；固定目标与抽样条件后，局部视频补算提供无偏梯度。'],
  '10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md': ['h3', 'write', '核对接收者前视的具体新颖性', '正权回归、门梯度、补算和前视均有近邻；待检验的是穿过原 FFN 按需取得未来教师来源的方式与成本。'],
  '11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md': ['h3', 'write', '收束教师来源方法并判断模态分块', '区分精确布局、共同选边、来源池化与身份误用；纯模态和混模态块的优劣随支持约束与实际读者改变。'],
  '08A_H3_CAUSAL_LIFECYCLE.md': ['h3', 'loop', '按最后一个读者追踪状态寿命', '本次主干隐藏行随层更新；目标音画 latent 与求解器历史跨步延续，末端裁剪由输出依赖决定。'],
  '07B_H3_WHOLE_MODEL.md': ['h3', 'decode', '从五十层联合主干走到音画解码', '两层 refiner 接入 50 层主干；最终视频经过 36 层 ViT 解码栈，左右声道分别使用同一音频解码器。'],

  '06C_FFN_INTERVENTIONS.md': ['shared', 'write', '同一次前馈干预在两边改变什么', '以实际残差边界比较清空激活和关闭写回，并用原版 HunyuanVideo 补充串行与并行结构的对照。'],
  '07_WAN_H3_COMPLETE_TOWERS.md': ['shared', 'loop', '把局部算子放回完整模型', '分别展开条件编码、主干层栈和解码支路，沿采样 latent 找到下一次调用的入口。'],
  '08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md': ['shared', 'loop', '依赖与数据寿命怎样产生研究机会', '24 项机会按六个机制阶段归位，每项说明可读信息、下游消费者、恢复方式与代价。'],
  '08C_LITERATURE_AUDIT.md': ['shared', 'attention', '在同一作用位点比较方法与证据', '把 H3 直接近邻与 Wan 方法的训练边界、质量指标和速度量纲对应到实际算子。'],
  'MECHANISM_LITERATURE_MATRIX.md': ['shared', 'attention', '把文献效果放回具体读取与写回', '从 Wan 机制位点扩展到 H3 的联合读取与双模态采样，区分方法效果、可达性推导和实际配对证据。'],
  '08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md': ['shared', 'loop', '优先检验能区分研究解释的问题', '将整模型覆盖、收益潜力和近邻证据合在同一决策视图，保留各候选的下一项区分性检验。'],
  '09_CONSTRUCTIVE_PHASE_RECOVERY.md': ['shared', 'attention', '让压缩后的读取保留相位与响应', '把来源视为携带 Value 的正权测度，通过相位联合矩或原 token 求积恢复 Z/U 与指定方向响应。'],
  '09A_CONSTRUCTION_LITERATURE.md': ['shared', 'attention', '从数学结构找到可执行的恢复操作', '沿群作用、联合矩、求积与状态降阶梳理来源，将每个操作接回它实际保持的量。'],
  '09B_FULL_SPECTRUM_SOLUTIONS.md': ['shared', 'loop', '为每项机制机会补齐恢复过程', '从具体后果出发，为 24 项机会给出可执行构造、数学前提和总成本的检查位置。'],
};

const STAGE_DETAIL = {
  encode: { title: '条件编码', wan: '首帧与文字形成请求内条件，目标视频另有噪声状态。', h3: '图文与参考媒体先编码，目标音频、视频分别初始化。' },
  entry: { title: '入口、位置与调制', wan: '固定条件与本步 latent 合成视频行，再按当前时间调制。', h3: '不同来源投影到共享宽度，保留原位置、角色及逐行时间。' },
  attention: { title: '注意力读取', wan: '视频自注意力写回后，当前视频 Query 再读取外部文本表。', h3: '条件、音频和视频读取同一层入口，并共享归一化分母。' },
  write: { title: '残差与前馈写回', wan: '交叉注意力后的本行状态进入 GELU FFN，再乘门控写回。', h3: '联合读取经 WO 与门控写回，SwiGLU 的新状态供下一层读取。' },
  loop: { title: '输出与采样', wan: '选中专家的 40 层产生速度；采样器更新下一步目标 latent。', h3: '50 层联合主干给出音画速度，两套采样器分别更新目标状态。' },
  decode: { title: '解码与执行', wan: '最终视频 latent 经 VAE 解码，按实际时间 cache 边界执行。', h3: '视频 ViT 解码和双声道音频解码分别读取最终目标 latent。' },
};

const COMPARE = [
  ['encode', '哪些条件可以预先编码？', '先辨认固定条件，再确定循环中重建的状态。',
    '01_INPUT_BRANCHES.md', '首帧 VAE 与 UMT5 在请求准备时产生固定条件。',
    '02B_H3_INPUT_AND_LOOP.md', '图文与参考媒体先编码；进入主干的条件行随后接受本步调制。'],
  ['entry', '原位置怎样参与当前读取？', '媒体坐标和内存地址分别记录，重排时原位置与行身份一起移动。',
    '03_INFORMATION_DEPENDENCY.md', '视频的原时空网格进入三轴 RoPE，查询内容来自当前调制状态。',
    '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md', '文本顺序、音频声道、媒体时间与条件角色共同确定原行身份。'],
  ['attention', '文字在何处改变视频？', '固定本次 latent 与布局，比较当前条件最早进入视频的读取。',
    '05_CROSS_ATTENTION.md', '首层先做视频自注意力，再由交叉注意力接入文字。',
    '05B_H3_SINGLE_STREAM.md', '首轮联合读取即可访问条件与声音，文字隐藏行也能接收媒体消息。'],
  ['write', '本行的新状态何时传给别处？', '逐行写回之后，下一次跨位置读取把变化继续传出。',
    '06_FFN.md', 'FFN 处理本行当前状态，下一层视频自注意力再读取更新后的来源。',
    '06B_H3_FFN.md', '新视频状态在下一层联合注意力中成为音频与条件行的 K/V 来源。'],
  ['loop', '哪些状态进入下一次采样？', '目标 latent 与求解器历史跨步延续；主干隐藏行按新入口重建。',
    '02_FLOW_MATCHING_AND_SAMPLING.md', '更新视频 latent，并按噪声阶段选用高噪或低噪专家。',
    '08A_H3_CAUSAL_LIFECYCLE.md', '音画 latent 分别写回；条件入口重新建立，再沿深度读取媒体。'],
  ['decode', '最后的读者怎样产生音画？', '把解码支路纳入误差传播与整片成本，记录实际分块和缓存边界。',
    '07A_WAN_WHOLE_MODEL.md', '16 通道视频 latent 交给因果卷积与空间注意力 VAE。',
    '07B_H3_WHOLE_MODEL.md', '视频经 36 层 ViT 解码栈，左右声道分别经过同一音频解码器。'],
];

const SHARED_CONNECTIONS = {
  'MECHANISM_LITERATURE_MATRIX.md': ['05_CROSS_ATTENTION.md', '05B_H3_SINGLE_STREAM.md', '比较外部文本读取与联合更新，按各自的作用位点解释文献与可检验的后果。'],
  '06C_FFN_INTERVENTIONS.md': ['06_FFN.md', '06B_H3_FFN.md', '在各自的原生残差边界比较同一种前馈干预。'],
  '07_WAN_H3_COMPLETE_TOWERS.md': ['07A_WAN_WHOLE_MODEL.md', '07B_H3_WHOLE_MODEL.md', '把局部计算放回各自的条件编码、完整主干和解码支路。'],
  '08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md': ['08B_WAN_WHOLE_SYSTEM.md', '08A_H3_CAUSAL_LIFECYCLE.md', '根据实际消费者和状态寿命定位整模型研究机会。'],
  '08C_LITERATURE_AUDIT.md': ['04_SELF_ATTENTION.md', '05C_H3_SPARSE_ROPE_TRANSFER.md', '对齐注意力的作用位点，再比较近邻方法、质量与速度证据。'],
  '08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md': ['08B_WAN_WHOLE_SYSTEM.md', '10_H3_CAUSAL_RECEIVER_SPARSITY.md', '从机制覆盖和可区分的预测判断下一项研究投入。'],
  '09_CONSTRUCTIVE_PHASE_RECOVERY.md': ['04_SELF_ATTENTION.md', '05C_H3_SPARSE_ROPE_TRANSFER.md', '在原位置及共同归一化的约束下，恢复被近似的读取函数。'],
  '09A_CONSTRUCTION_LITERATURE.md': ['04_SELF_ATTENTION.md', '05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md', '把数学结构对应到原坐标、来源统计和可执行的恢复操作。'],
  '09B_FULL_SPECTRUM_SOLUTIONS.md': ['08B_WAN_WHOLE_SYSTEM.md', '08A_H3_CAUSAL_LIFECYCLE.md', '沿各自完整执行链核对恢复过程、成立条件和总代价。'],
};

function readJson(file) { return JSON.parse(fs.readFileSync(file, 'utf8')); }

function gitBlob(bytes) {
  return crypto.createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
}

function resolveTreeDir() {
  const candidates = [option('--tree'), process.env.FFNDS_TREE];
  if (fs.existsSync(OUT_FILE)) {
    try { candidates.push(readJson(OUT_FILE).source?.tree); } catch { /* Ignore an unreadable previous output. */ }
  }
  return candidates.filter(Boolean).map((candidate) => path.resolve(candidate))
    .find((candidate) => fs.existsSync(path.join(candidate, 'README.md'))) || null;
}

function sourceIdentity(dir, suppliedCommit) {
  const manifestPath = path.resolve(dir, '..', '..', 'source-manifest.json');
  let manifest = null;
  if (fs.existsSync(manifestPath)) manifest = readJson(manifestPath);
  let commit = suppliedCommit || manifest?.commit || '';
  let blobs;
  let origin;
  if (manifest) {
    if (manifest.repository !== 'Qesire/FFNDS' || manifest.commit !== commit) {
      throw new Error('源快照清单与请求的 FFNDS 提交不一致');
    }
    blobs = new Map(manifest.files.filter((entry) => entry.path.startsWith(`${TREE_PATH}/`))
      .map((entry) => [entry.path.slice(TREE_PATH.length + 1), entry.sha]));
    origin = 'git-blob-manifest';
  } else {
    const repoRoot = execFileSync('git', ['-C', dir, 'rev-parse', '--show-toplevel'], { encoding: 'utf8', timeout: 10000 }).trim();
    if (!commit) commit = execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8', timeout: 10000 }).trim();
    const entries = execFileSync('git', ['-C', repoRoot, 'ls-tree', '-rz', commit, '--', TREE_PATH], { encoding: 'utf8', timeout: 10000 });
    blobs = new Map(entries.split('\0').filter(Boolean).map((line) => {
      const [header, filename] = line.split('\t');
      return [filename.slice(TREE_PATH.length + 1), header.split(' ')[2]];
    }));
    origin = 'local-git-tree';
  }
  if (!/^[a-f\d]{40}$/i.test(commit) || !blobs.size) throw new Error('生成研究树需要完整提交 SHA 与对应的源文件清单');
  for (const [file, expected] of blobs) {
    const local = path.join(dir, file);
    if (!fs.existsSync(local) || gitBlob(fs.readFileSync(local)) !== expected) {
      throw new Error(`源文件与固定提交不一致：${file}`);
    }
  }
  return { commit, blobs, origin };
}

function splitRow(line) {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
}

function cellInfo(cell) {
  const links = [];
  const text = cell.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, href) => {
    links.push({ label: label.trim(), href: href.trim() });
    return label;
  }).replace(/\*\*/g, '').trim();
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
    if (rows.length >= 3 && rows[1].every((cell) => /^:?-{2,}:?$/.test(cell))) {
      tables.push({ header: rows[0], rows: rows.slice(2) });
    }
  }
  return tables;
}

function extractLinks(markdown) {
  return [...markdown.matchAll(/\[([^\]]+)\]\(([^)\s]+)\)/g)]
    .map((match) => ({ label: match[1].trim(), href: match[2].trim() }));
}

function resolveRepositoryLink(file, href) {
  if (!href || /^(?:[a-z][a-z\d+.-]*:|\/\/|\/)/i.test(href)) return null;
  const [target, fragment] = href.split('#', 2);
  if (!target) return null;
  const repoPath = path.posix.normalize(path.posix.join(TREE_PATH, path.posix.dirname(file), target.split('?')[0]));
  if (repoPath === '..' || repoPath.startsWith('../')) return null;
  return { repoPath, fragment: fragment ? `#${fragment}` : '' };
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
  if (/BLOCK_TRAINING/i.test(file)) return '训练构造';
  if (/CAUSAL_RECEIVER|FUNCTIONAL_SPARSE|BORDER_COMPLETION|CONDITIONAL_RELAY/i.test(file)) return '研究推导';
  return '讲义';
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

function portalPathFor(file) {
  if (PORTAL_PATHS[file]) return PORTAL_PATHS[file];
  const id = PORTAL_LINKS[file];
  return id ? `questions/${id.split(':')[1]}/` : null;
}

function buildResearchTree(dir, { sourceCommit = option('--source-commit') } = {}) {
  const identity = sourceIdentity(dir, sourceCommit);
  const repoHref = (repoPath, fragment = '') => `${REPO_URL}/blob/${identity.commit}/${repoPath}${fragment}`;
  const sourceHref = (file) => repoHref(`${TREE_PATH}/${file}`);
  const files = fs.readdirSync(dir).filter((file) => file.endsWith('.md') && file !== 'README.md');
  const unknown = files.filter((file) => !FILE_META[file]);
  if (unknown.length) throw new Error(`请为新增讲义登记模型、阶段与摘要：${unknown.join(', ')}`);
  const missing = Object.keys(FILE_META).filter((file) => !files.includes(file));
  if (missing.length) throw new Error(`固定源目录缺少讲义：${missing.join(', ')}`);
  const entryTable = parseTables(fs.readFileSync(path.join(dir, 'README.md'), 'utf8'))
    .find((table) => table.header[0] === '停下来的地方' && table.header.includes('固定什么，改变什么'));
  const entries = new Map();
  for (const row of entryTable?.rows || []) {
    for (const link of cellInfo(row[0]).links) {
      const target = resolveRepositoryLink('README.md', link.href);
      const file = target?.repoPath.slice(TREE_PATH.length + 1);
      if (FILE_META[file] && !entries.has(file)) {
        entries.set(file, { fix: cellInfo(row[1] || '').text, earliest: cellInfo(row[2] || '').text });
      }
    }
  }

  const nodes = new Map(Object.entries(FILE_META).map(([file, [scope, stageKey, title, summary]]) => {
    const markdown = fs.readFileSync(path.join(dir, file), 'utf8');
    const internal = [], evidence = [], external = [];
    for (const link of extractLinks(markdown)) {
      if (/^https?:/i.test(link.href)) { external.push(link); continue; }
      const resolved = resolveRepositoryLink(file, link.href);
      if (!resolved) continue;
      const withinTree = resolved.repoPath.startsWith(`${TREE_PATH}/`);
      const relative = withinTree ? resolved.repoPath.slice(TREE_PATH.length + 1) : null;
      const href = repoHref(resolved.repoPath, resolved.fragment);
      if (relative && FILE_META[relative] && relative !== file) {
        internal.push({ file: relative, title: link.label, href, portal: PORTAL_LINKS[relative] || null, portalPath: portalPathFor(relative) });
      } else if (relative && relative !== file && identity.blobs.has(relative) && /\.(json|py|md)$/i.test(relative)) {
        evidence.push({ label: link.label, file: relative, href, sourcePath: resolved.repoPath });
      } else if (!withinTree) {
        external.push({ label: link.label, href, scope: 'repository', sourcePath: resolved.repoPath });
      }
    }
    const entry = entries.get(file);
    return [file, {
      id: file.replace(/\.md$/, ''), file, title, summary, scope,
      models: scope === 'shared' ? ['wan', 'h3'] : [scope], stageKey,
      kind: kindOf(file), href: sourceHref(file), portal: PORTAL_LINKS[file] || null, portalPath: portalPathFor(file),
      source: { commit: identity.commit, path: `${TREE_PATH}/${file}`, blob: identity.blobs.get(file) },
      fix: entry?.fix || '', earliest: entry?.earliest || '',
      internal: dedupe(internal, (item) => item.href),
      evidence: dedupe(evidence, (item) => item.href),
      external: dedupe(external, (item) => item.href),
    }];
  }));

  const spectrum = readJson(path.join(dir, 'assets', 'research_spectrum', 'model-research-spectrum.json'));
  const causal = readJson(path.join(dir, 'assets', 'research_spectrum', 'h3-causal-opportunities.json'));
  const sourceStageKeys = spectrum.stages.map((stage) => stage.id);
  if (JSON.stringify(sourceStageKeys) !== JSON.stringify(STAGE_KEYS)) throw new Error('整模型研究谱的阶段已变化，请核对两侧的对齐关系');
  const stagesFor = (model) => STAGE_KEYS.map((stageKey, index) => ({
    id: `${model}-${stageKey}`, stageKey, order: String(index + 1).padStart(2, '0'),
    title: STAGE_DETAIL[stageKey].title, detail: STAGE_DETAIL[stageKey][model],
    nodes: [...nodes.values()].filter((node) => node.scope === model && node.stageKey === stageKey),
    research: [], researchNote: '',
    opportunities: spectrum.opportunities.filter((item) => item.stage === stageKey && item.models.includes(model === 'wan' ? 'Wan' : 'H3'))
      .map((item) => ({ id: item.id, title: item.title, status: item.status })),
  }));

  const endpoint = (file, text) => {
    const node = nodes.get(file);
    return { text, file, nodeId: node.id, href: node.href, portal: node.portal, portalPath: node.portalPath };
  };
  const compare = COMPARE.map(([stageKey, question, summary, wanFile, wanText, h3File, h3Text]) => ({
    id: `compare-${stageKey}`, stageKey, question, summary, type: 'mechanism-comparison',
    wan: endpoint(wanFile, wanText), h3: endpoint(h3File, h3Text),
  }));
  const shared = [...nodes.values()].filter((node) => node.scope === 'shared').map((node) => {
    const [wan, h3, reason] = SHARED_CONNECTIONS[node.file];
    return { ...node, connections: [
      { model: 'wan', type: 'mechanism-comparison', reason, ...endpoint(wan, nodes.get(wan).summary) },
      { model: 'h3', type: 'mechanism-comparison', reason, ...endpoint(h3, nodes.get(h3).summary) },
    ] };
  });

  return {
    schema: SCHEMA, revision: 2, generatedAt: new Date().toISOString(),
    source: { repo: REPO_URL, branch: BRANCH, path: TREE_PATH, commit: identity.commit, tree: '', verification: identity.origin, verifiedFiles: identity.blobs.size },
    root: { title: '沿两种模型追踪信息如何成为音画', summary: '两侧按同一组机制阶段展开，中间主题连接各自的实际读取与写回边界。' },
    trees: [
      { id: 'wan', title: 'Wan2.2 I2V A14B', summary: '视频逐层更新，外部文本表在交叉注意力处提供条件。每次调用选择一套 40 层专家。', stages: stagesFor('wan'), extra: [], research: [] },
      { id: 'h3', title: 'MiniMax-H3-Base-FL2VA', summary: '条件、声音与视频在 50 层共享主干中联合读取，目标音画 latent 由采样器分别更新。', stages: stagesFor('h3'), extra: [],
        research: causal.opportunities.map((item) => ({ id: item.id, title: item.title, detail: item.site, status: item.status, mechanism: item.mechanism })) },
    ],
    band: {
      compare, shared,
      spectrum: { portal: 'question:wan-h3-research-spectrum', stages: spectrum.stages.map((stage) => ({
        id: stage.id, name: STAGE_DETAIL[stage.id].title, sourceName: stage.name, question: stage.question,
        opportunities: spectrum.opportunities.filter((item) => item.stage === stage.id)
          .map((item) => ({ id: item.id, title: item.title, models: item.models, kind: item.kind, status: item.status })),
      })) },
    },
  };
}

function validate(tree, seed) {
  const problems = [];
  const catalogIds = new Set(seed.nodes.map((node) => node.id));
  const nodeByFile = new Map();
  const scopes = new Set(['wan', 'h3', 'shared']);
  const commit = tree.source?.commit;
  const expectedPrefix = `${REPO_URL}/blob/${commit}/${TREE_PATH}/`;
  const visit = (node, expectedScope) => {
    if (!node.file || !node.title || !node.summary || !node.href) problems.push(`节点字段缺失：${node.file || node.id}`);
    if (nodeByFile.has(node.file)) problems.push(`讲义重复展示：${node.file}`);
    else nodeByFile.set(node.file, node);
    if (!scopes.has(node.scope) || node.scope !== expectedScope || FILE_META[node.file]?.[0] !== node.scope) problems.push(`模型归属不一致：${node.file}`);
    if (!STAGE_KEYS.includes(node.stageKey) || FILE_META[node.file]?.[1] !== node.stageKey) problems.push(`机制阶段不一致：${node.file}`);
    if (!node.href.startsWith(expectedPrefix) || node.source?.commit !== commit || !/^[a-f\d]{40}$/i.test(node.source?.blob || '')) problems.push(`源版本未绑定：${node.file}`);
    if (node.portal && !catalogIds.has(node.portal)) problems.push(`门户条目不存在：${node.portal}`);
    if (node.portalPath) {
      const base = node.portal ? `questions/${node.portal.split(':')[1]}/` : '';
      if (!base || !node.portalPath.startsWith(base) || /(?:^|\/)\.\.(?:\/|$)/.test(node.portalPath) || /^\/|^https?:/i.test(node.portalPath)) {
        problems.push(`门户路径不匹配：${node.file}`);
      } else if (node.portalPath !== base) {
        const route = path.join(PORTAL, 'src', 'pages', node.portalPath.replace(/\/$/, '') + '.astro');
        if (!fs.existsSync(route)) problems.push(`门户细节页不存在：${node.portalPath}`);
      }
    }
  };
  for (const entry of tree.trees || []) {
    if (JSON.stringify(entry.stages.map((stage) => stage.stageKey)) !== JSON.stringify(STAGE_KEYS)) problems.push(`阶段未对齐：${entry.id}`);
    for (const stage of entry.stages) {
      if (!stage.nodes.length) problems.push(`阶段没有节点：${stage.id}`);
      for (const node of stage.nodes) {
        if (node.stageKey !== stage.stageKey) problems.push(`讲义位点与阶段不一致：${node.file}`);
        visit(node, entry.id);
      }
    }
    for (const node of entry.extra || []) visit(node, entry.id);
  }
  for (const node of tree.band?.shared || []) visit(node, 'shared');
  for (const node of nodeByFile.values()) {
    for (const link of node.internal || []) {
      if (!nodeByFile.has(link.file) || !link.href?.startsWith(expectedPrefix + link.file)) problems.push(`关联讲义目标不匹配：${node.file} → ${link.file}`);
    }
    if (node.scope === 'shared') {
      if (node.connections?.length !== 2 || new Set(node.connections.map((link) => link.model)).size !== 2) problems.push(`共用主题需要两侧端点：${node.file}`);
      for (const link of node.connections || []) {
        if (nodeByFile.get(link.file)?.scope !== link.model || !link.reason) problems.push(`共用主题端点不匹配：${node.file} → ${link.file}`);
      }
    }
  }
  if (nodeByFile.size !== Object.keys(FILE_META).length) problems.push('源讲义覆盖不完整');
  if (JSON.stringify((tree.band?.compare || []).map((row) => row.stageKey)) !== JSON.stringify(STAGE_KEYS)) problems.push('跨模型主题未覆盖六阶段');
  for (const row of tree.band?.compare || []) {
    for (const model of ['wan', 'h3']) if (nodeByFile.get(row[model]?.file)?.scope !== model) problems.push(`对照端点不匹配：${row.id}/${model}`);
  }
  if (tree.schema !== SCHEMA || tree.revision !== 2) problems.push('schema 或数据修订版本不匹配');
  if (!/^[a-f\d]{40}$/i.test(commit || '')) problems.push('缺少完整源提交');
  return problems;
}

function main() {
  const sourceCommit = option('--source-commit');
  if (flag('--source-commit') && !/^[a-f\d]{40}$/i.test(sourceCommit || '')) {
    throw new Error('--source-commit 必须是完整的 40 位 Git commit SHA');
  }
  const seed = readJson(SEED_FILE);
  const dir = resolveTreeDir();
  if (flag('--check')) {
    const current = readJson(OUT_FILE);
    const problems = validate(current, seed);
    if (dir) {
      const fresh = buildResearchTree(dir, { sourceCommit });
      const stable = (value) => JSON.stringify({ ...value, generatedAt: '', source: { ...value.source, tree: '', verification: '' } });
      if (stable(fresh) !== stable(current)) problems.push('派生文件与固定 FFNDS 源目录不一致，请运行 --write');
    }
    if (problems.length) throw new Error(problems.join('\n'));
    console.log(`✓ 研究树数据一致（2 棵树、6 个对齐阶段、${current.band.shared.length} 个双侧主题）`);
    return;
  }
  if (!flag('--write')) throw new Error('用法：node scripts/build-research-tree.cjs (--write | --check) [--tree <FFNDS learning_tree 目录>] [--source-commit <完整 commit SHA>]');
  if (!dir) throw new Error('请用 --tree 或 FFNDS_TREE 指定固定版本的 learning_tree 源目录');
  const tree = buildResearchTree(dir, { sourceCommit });
  const problems = validate(tree, seed);
  if (problems.length) throw new Error(problems.join('\n'));
  fs.writeFileSync(OUT_FILE, `${JSON.stringify(tree, null, 2)}\n`);
  console.log(`✓ 已派生 ${Object.keys(FILE_META).length} 份讲义；两侧六阶段对齐；${tree.band.shared.length} 个共用主题均有实际端点`);
}

if (require.main === module) {
  try { main(); } catch (error) { console.error(error.message); process.exitCode = 1; }
}

module.exports = { buildResearchTree, validate, resolveRepositoryLink, gitBlob };
