// Source-derived coordinate arithmetic and small, explicit teaching fixtures.
// This module does not execute H3, register an operator, or measure a GPU kernel.
export const sourceRevision = '7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9';
const sourceRoot = `https://github.com/huggingface/diffusers/blob/${sourceRevision}/src/diffusers/`;
const preparationSource = sourceRoot + 'modular_pipelines/minimax_h3/before_denoise.py';
const transformerSource = sourceRoot + 'models/transformers/transformer_minimax_h3.py';
const denoiseSource = sourceRoot + 'modular_pipelines/minimax_h3/denoise.py';

export const mechanismSteps = [
  {
    id: 'inputs', title: '准备条件与初始目标 latent', phase: 'request',
    input: '编码后的提示词、可选参考媒体及目标生成规格。',
    operation: '取用相应编码器的条件输出，并生成目标噪声。请求条件随后保持，目标 latent 进入采样循环。',
    output: '条件表示和初始视频、音频 latent。',
    invariant: '提示词条件与生成状态有不同角色；更换执行行地址不应重新抽取噪声。',
    clock: '采样时间控制去噪进度，RoPE 媒体位置表示另一种时间。',
    source: preparationSource, sourceLabel: 'before_denoise.py · 生成输入准备', evidence: 'pinned-source',
  },
  {
    id: 'patch', title: '把 latent 转成原 token 行', phase: 'request',
    input: '视频 latent 网格和左右声道音频 latent。',
    operation: '视频按原生 patch_size=(1,2,2) patchify，再以 t、h、w 的顺序展平；音频按声道优先展开。',
    output: '可由原网格坐标找回的视频行，以及 L0…L(U−1)、R0…R(U−1) 音频行。',
    invariant: '4×4×4 是后续把 64 个视频 token 分组的候选 tile，不是原生 latent patch。',
    clock: '音频 latent 使用 40 Hz 网格；视频 token 的时间间距由视频编码器的压缩节律决定。',
    source: preparationSource, sourceLabel: 'before_denoise.py · patchify 与音频 reshape', evidence: 'pinned-source',
  },
  {
    id: 'positions', title: '为原 token 赋位置和角色', phase: 'request',
    input: '原 token 身份、条件前缀长度、视频网格与媒体时间。',
    operation: '建立 position_ids、token_tags、各模态行索引，并为采样步骤编排逐行 timestep_indices。',
    output: '每个 token 的原三维 RoPE 坐标、角色和逐步调制索引计划。',
    invariant: '文本前缀坐标 (s,0,0) 表示序列索引；它不能被解释成音频的物理时刻。',
    clock: '左右声道同一 u 共享时间坐标，在宽度轴使用不同端点。',
    source: preparationSource, sourceLabel: 'before_denoise.py · position_ids 与 token_tags', evidence: 'pinned-source',
  },
  {
    id: 'project', title: '投影并写入共享隐藏序列', phase: 'step',
    input: '本步视频、音频 latent 行，以及重用的上下文表示和原行索引。',
    operation: '使用对应输入投影；上下文经 context_embedder 和 token refiner 后，按索引散射到共享缓冲区。',
    output: '单流 Transformer 的隐藏序列 H₀。',
    invariant: '共享注意力从同一序列读取各模态；输入投影仍保留各自的参数。',
    clock: '条件行、目标视频行和目标音频行保留各自的逐行时间索引。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · forward 输入投影', evidence: 'pinned-source',
  },
  {
    id: 'modulate', title: '按本行身份执行 AdaLN', phase: 'layer',
    input: '本层隐藏行和时间嵌入。',
    operation: '归一化后读取本行的缩放与偏移；AdaLN 索引由 timestep_indices×3+token_tags 构造。',
    output: '供本层注意力读取的已调制隐藏行。',
    invariant: '执行重排时，时间索引与模态标签必须跟着原 token 移动。',
    clock: '这里读取去噪时间；RoPE 随后读取原 token 的媒体或上下文位置。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · AdaLN 与 block.forward', evidence: 'pinned-source',
  },
  {
    id: 'qkv', title: '生成每头 Q、K、V', phase: 'layer',
    input: '同一份已调制隐藏行。',
    operation: '使用本层共享 QKV 投影，并拆分注意力头。',
    output: '逐 token、逐 head 的查询、键和值。',
    invariant: '改变 K 的执行行顺序时必须对 V 使用同一个置换。',
    clock: 'Q、K、V 已含本步调制信息，但还没有应用本层 RoPE。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · attention processor', evidence: 'pinned-source',
  },
  {
    id: 'qknorm', title: '对每头 Q/K 做 RMSNorm', phase: 'layer',
    input: '投影后的 Q 与 K。',
    operation: '分别按每头的特征维进行 RMSNorm；V 不经过这一步 Q/K 归一化。',
    output: 'post-Norm、pre-RoPE 的内容向量。',
    invariant: '分轴 RoPE 并不保证这些内容向量只依赖对应的坐标轴。',
    clock: '若研究内容投影，应明确它位于归一化之后、旋转之前。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · Q/K RMSNorm', evidence: 'pinned-source',
  },
  {
    id: 'rope', title: '按原位置旋转 Q/K', phase: 'layer',
    input: '归一化后的 Q/K 与原 position_ids。',
    operation: '在 128 维头中旋转 96 维，保留 32 维；时间、高度、宽度各占 16 对旋转坐标。',
    output: '包含原相对位置相位的 Q̃ 与 K̃。',
    invariant: '重排可以改变存储地址；用新地址重新生成位置通常会改变注意力算子。',
    clock: '视频非均匀时间、音视频共用时间偏移和左右声道宽度位置都随 token 携带。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · RoPE 与 apply_rotary_emb', evidence: 'pinned-source',
  },
  {
    id: 'scores', title: '计算允许边的逐 token 分数', phase: 'layer',
    input: 'Q̃、K̃ 及允许读取的 key 集合。',
    operation: '原 dense 路径计算缩放点积。研究中的块摘要可在此选择候选边，选中后仍读取原 Q̃/K̃。',
    output: '允许边的精确 token logit。',
    invariant: '块重要性摘要不是 token logit；执行 tile 覆盖到的额外边仍需由 mask 排除。',
    clock: '重排与稀疏路由是可选插入操作，不是原 dense H3 新增的层。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · scaled dot-product attention', evidence: 'pinned-source-with-proposed-insertion',
  },
  {
    id: 'joint_softmax', title: '在同一分母下读取所有来源', phase: 'layer',
    input: '该查询允许的所有 logit 与对应 V。',
    operation: '在共同 softmax 分母中归一化，再加权求和；分块执行必须合并分母和加权分子。',
    output: '每个查询、每个 head 的注意力输出。',
    invariant: '只裁视频 key 也会改变保留音频边的权重；各来源独立 softmax 后直接相加会丢失来源份额。',
    clock: '重复索引会重复计入质量；padding key 必须被排除，而不只是把 V 置零。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · 非因果联合注意力', evidence: 'pinned-source',
  },
  {
    id: 'residual_ffn', title: '写回注意力，再运行本层 FFN', phase: 'layer',
    input: '原残差行、各 head 的注意力输出及本层门控。',
    operation: '恢复查询行身份，拼接 heads 并经输出投影；门控残差写回后执行逐行调制、FFN 和第二次残差写回。',
    output: '送入下一层的更新隐藏行。',
    invariant: '若各 head 使用不同查询置换，必须先恢复行身份再拼接；本层 FFN 能读取刚更新的注意力结果。',
    clock: '后续层重新生成 Q/K/V；本层归一化后的 Q/K 不是跨层固定表示。',
    source: transformerSource, sourceLabel: 'transformer_minimax_h3.py · attention output 与 block.forward', evidence: 'pinned-source',
  },
  {
    id: 'writeback', title: '选出目标预测并推进采样', phase: 'sampler',
    input: '最终隐藏序列、原模态索引、当前目标 latent 和对应采样器状态。',
    operation: '最终归一化及输出投影后，按原 video_indices/audio_indices 取回预测；各采样器写回目标 latent。',
    output: '下一采样步的目标状态；完成采样后送入对应解码器。',
    invariant: '预测头的取行顺序必须还原原视频网格与左右声道身份，参考条件行不应当作目标更新。',
    clock: '下一步重用请求条件并读取新目标 latent；上一层的上下文隐藏行不直接成为下一步提示词。',
    source: denoiseSource, sourceLabel: 'denoise.py 与 transformer.forward · 预测选择及采样写回', evidence: 'pinned-source',
  },
].map(step => Object.freeze(step));
Object.freeze(mechanismSteps);

const contextLength = 8;
const videoShape = [8, 8, 8];
const videoCount = 512;
const tileSize = 64;
const pixelSpans = [1, 4, 4, 4, 4];
const fixtureScope = '源码坐标公式的小尺寸教学实例：8 个纯文本上下文、8×8×8 个视频 token、每声道 100 或 128 个音频 token；不是 H3 激活或性能实测。';

function choice(value, allowed, name) {
  if (!allowed.includes(value)) throw new RangeError(`Unknown ${name}: ${String(value)}`);
  return value;
}

function videoTime(t) {
  let frames = 0;
  for (let i = 0; i < t; i++) frames += pixelSpans[i % pixelSpans.length];
  return frames * 40 / 24;
}

function cubeIndex(t, h, w) {
  const cube = (Math.floor(t / 4) * 2 + Math.floor(h / 4)) * 2 + Math.floor(w / 4);
  return cube * 64 + (t % 4) * 16 + (h % 4) * 4 + w % 4;
}

function usedPosition(token, policy) {
  if (policy === 'renumber') return [token.newIndex, 0, 0];
  const position = [...token.originalPosition];
  if (policy === 'reset_modal' && token.modality !== 'context') position[0] -= contextLength;
  return position;
}

function composition(rows) {
  const groups = new Map();
  for (const row of rows) {
    const label = row.modality === 'audio' ? row.channel : row.modality === 'video' ? 'V' : 'C';
    const index = row.modality === 'audio' ? row.indices.time
      : row.modality === 'context' ? row.indices.index
        : (row.indices.t * 8 + row.indices.h) * 8 + row.indices.w;
    const group = groups.get(label) ?? {label, modality: row.modality, channel: row.channel, count: 0, indexMin: index, indexMax: index};
    group.count++;
    group.indexMin = Math.min(group.indexMin, index);
    group.indexMax = Math.max(group.indexMax, index);
    groups.set(label, group);
  }
  return [...groups.values()];
}

function makeTile(rows, index, start, origin, extra = {}) {
  const parts = composition(rows);
  return {
    index, start, end: start + rows.length, origin, count: rows.length,
    capacity: tileSize, paddingRequired: tileSize - rows.length,
    composition: parts, rows,
    mixedChannels: parts.filter(part => part.modality === 'audio').length > 1,
    mixedModalities: new Set(parts.map(part => part.modality)).size > 1,
    ...extra,
  };
}

/** Carry original positions through a physical row permutation. The other
 * policies are deliberate changes of the attention coordinates, not optimizations.
 * Tile start/end are half-open indices in the explicitly named origin. */
export function layoutSnapshot({layout = 'raster', positionPolicy = 'carry', audioPerChannel = 100, selectedId = 'V:1:0:4'} = {}) {
  choice(layout, ['raster', 'cube', 'interleave'], 'layout');
  choice(positionPolicy, ['carry', 'renumber', 'reset_modal'], 'position policy');
  choice(audioPerChannel, [100, 128], 'audio length');
  const videoOffset = contextLength + 2 * audioPerChannel;
  const tokens = [];
  const add = token => {
    token.usedPosition = usedPosition(token, positionPolicy);
    tokens.push(token);
  };
  for (let index = 0; index < contextLength; index++) {
    add({id: `C:${index}`, modality: 'context', role: 'prompt_context', modalityTag: 1,
      channel: null, indices: {index}, originalIndex: index, newIndex: index,
      originalPosition: [index, 0, 0], audioLocalIndex: null, executionAudioIndex: null});
  }
  for (const [channelIndex, channel] of ['L', 'R'].entries()) {
    for (let time = 0; time < audioPerChannel; time++) {
      const audioLocalIndex = channelIndex * audioPerChannel + time;
      const executionAudioIndex = layout === 'interleave' ? 2 * time + channelIndex : audioLocalIndex;
      add({id: `A:${channel}:${time}`, modality: 'audio', role: 'target_audio', modalityTag: 2,
        channel, indices: {channel, time}, originalIndex: contextLength + audioLocalIndex,
        newIndex: contextLength + executionAudioIndex,
        originalPosition: [contextLength + time, 0, channelIndex * 28],
        audioLocalIndex, executionAudioIndex, timeSeconds: time / 40,
        stereoPartnerId: `A:${channel === 'L' ? 'R' : 'L'}:${time}`});
    }
  }
  for (let t = 0; t < 8; t++) for (let h = 0; h < 8; h++) for (let w = 0; w < 8; w++) {
    const videoIndex = (t * 8 + h) * 8 + w;
    const rotaryTime = videoTime(t);
    add({id: `V:${t}:${h}:${w}`, modality: 'video', role: 'target_video', modalityTag: 0,
      channel: null, indices: {t, h, w}, originalIndex: videoOffset + videoIndex,
      newIndex: videoOffset + (layout === 'cube' ? cubeIndex(t, h, w) : videoIndex),
      originalPosition: [contextLength + rotaryTime, h * 4, w * 4],
      audioLocalIndex: null, executionAudioIndex: null, timeSeconds: rotaryTime / 40,
      nearestAudioId: `A:L:${Math.min(audioPerChannel - 1, Math.round(rotaryTime))}`});
  }
  tokens.sort((a, b) => a.newIndex - b.newIndex);
  const selected = tokens.find(token => token.id === selectedId);
  if (!selected) throw new RangeError(`Unknown token: ${String(selectedId)}`);
  const localAudio = tokens.filter(token => token.modality === 'audio');
  const localTiles = [];
  for (let start = 0; start < localAudio.length; start += tileSize) {
    localTiles.push(makeTile(localAudio.slice(start, start + tileSize), start / tileSize, start, 'audio-local'));
  }
  const allGlobalTiles = [];
  for (let start = 0; start < tokens.length; start += tileSize) {
    allGlobalTiles.push(makeTile(tokens.slice(start, start + tileSize), start / tileSize, start, 'joint-sequence'));
  }
  const channelPureTiles = [];
  for (const channel of ['L', 'R']) {
    const rows = localAudio.filter(token => token.channel === channel).sort((a, b) => a.indices.time - b.indices.time);
    for (let start = 0; start < audioPerChannel; start += tileSize) {
      channelPureTiles.push(makeTile(rows.slice(start, start + tileSize), channelPureTiles.length, start, 'channel-local', {channel}));
    }
  }
  const localVideo = tokens.filter(token => token.modality === 'video');
  const videoTiles = [];
  for (let start = 0; start < localVideo.length; start += tileSize) {
    videoTiles.push(makeTile(localVideo.slice(start, start + tileSize), start / tileSize, start, 'video-local'));
  }
  const reference = tokens.find(token => token.id === 'C:0');
  const originalDelta = selected.originalPosition.map((x, i) => x - reference.originalPosition[i]);
  const usedDelta = selected.usedPosition.map((x, i) => x - reference.usedPosition[i]);
  const changed = token => token.usedPosition.some((x, i) => x !== token.originalPosition[i]);
  const changedCount = tokens.filter(changed).length;
  const displacement = token => token.usedPosition.map((x, i) => x - token.originalPosition[i]);
  const anchorDisplacement = displacement(reference);
  const equivalent = tokens.every(token => displacement(token).every((x, i) => x === anchorDisplacement[i]));
  const positionCheck = {
    unchangedCount: tokens.length - changedCount, changedCount, selectedChanged: changed(selected),
    referenceId: reference.id, originalDelta, usedDelta,
    relativeCoordinateError: Math.max(...originalDelta.map((x, i) => Math.abs(x - usedDelta[i]))),
    unitFrequencyPhaseError: Math.max(...originalDelta.map((x, i) => Math.hypot(Math.cos(x) - Math.cos(usedDelta[i]), Math.sin(x) - Math.sin(usedDelta[i])))),
    equivalent,
    note: positionPolicy === 'carry'
      ? '原坐标随 token 移动；另需同步 K/V、mask 和行元数据，并恢复查询输出顺序。'
      : positionPolicy === 'reset_modal'
        ? '音频和视频同时减去上下文前缀偏移，媒体之间的相对时间保持；媒体与上下文之间的相对相位发生变化。'
        : '以新执行行号替代原三维坐标，同时丢失原空间位置、声道端点和非均匀视频时间。',
  };
  return {
    scope: fixtureScope, revision: sourceRevision,
    params: {layout, positionPolicy, audioPerChannel, selectedId},
    counts: {context: contextLength, audioPerChannel, audio: 2 * audioPerChannel, video: videoCount, total: tokens.length},
    shape: {video: [...videoShape], cube: [4, 4, 4], context: [8], audio: [2, audioPerChannel], tileSize},
    tokens, selected, selectedTile: allGlobalTiles[Math.floor(selected.newIndex / tileSize)],
    videoTiles: {local: videoTiles},
    selectedVideoTile: selected.modality === 'video' ? videoTiles[Math.floor((selected.newIndex - videoOffset) / tileSize)] : null,
    audioTiles: {local: localTiles, global: allGlobalTiles.filter(tile => tile.rows.some(token => token.modality === 'audio')), channelPure: channelPureTiles},
    positionCheck,
  };
}

export const attentionCases = Object.freeze([
  {id: 'dense', label: '完整联合读取', description: '同一个查询同时读取上下文、左右音频和两个视频 key。'},
  {id: 'prune_video', label: '只删一个视频 key', description: '保留两条音频边，但它们的共同分母随视频质量的删除而缩小。'},
  {id: 'drop_source_mass', label: '丢弃来源份额的错误对照', description: '每个来源单独 softmax，再直接相加；三个来源各自获得总权重 1。'},
  {id: 'pooled_score', label: '用均值摘要选视频块', description: '摘要只用于选块。保留块仍用原 key/value 执行精确的逐 token 注意力。'},
].map(item => Object.freeze(item)));

// This intentionally tiny single-query fixture uses q=(sqrt(2),0), hence
// q·(log(mass),0)/sqrt(2)=log(mass). It is not an alternative runtime engine.
function rowStatistics(rows, weights) {
  const probabilityTotal = weights.reduce((sum, weight) => sum + weight, 0);
  const shares = {context: 0, audio: 0, video: 0};
  const groups = ['context', 'audio', 'video'].map(modality => {
    let mass = 0;
    let numerator = 0;
    let share = 0;
    rows.forEach((row, i) => {
      if (row.modality !== modality || !row.kept) return;
      const rawMass = Math.exp(row.logit);
      mass += rawMass;
      numerator += rawMass * row.value;
      share += weights[i];
    });
    shares[modality] = share;
    return {modality, mass, share, conditionalOutput: mass === 0 ? null : numerator / mass};
  });
  return {probabilityTotal, output: rows.reduce((sum, row, i) => sum + weights[i] * row.value, 0), audioShare: shares.audio, shares, groups};
}

export function executeAttentionCase({case: caseId = 'dense'} = {}) {
  const descriptor = attentionCases.find(item => item.id === caseId);
  if (!descriptor) throw new RangeError(`Unknown attention case: ${String(caseId)}`);
  const query = [Math.SQRT2, 0];
  const headDim = query.length;
  const fixtureRows = caseId === 'pooled_score' ? [
    ['C:0', 'context', 'C', 0, 2],
    ['A:L:0', 'audio', 'A', Math.log(2), 10],
    ['A:R:0', 'audio', 'A', Math.log(2), 6],
    ['V:A:0', 'video', 'V:A', 2, -2],
    ['V:A:1', 'video', 'V:A', -2, 4],
    ['V:B:0', 'video', 'V:B', 0.5, 3],
    ['V:B:1', 'video', 'V:B', 0.5, 5],
  ] : [
    ['C:0', 'context', 'C', 0, 2],
    ['A:L:0', 'audio', 'A', Math.log(2), 10],
    ['A:R:0', 'audio', 'A', Math.log(2), 6],
    ['V:0', 'video', 'V:0', Math.log(3), -2],
    ['V:1', 'video', 'V:1', Math.log(4), 4],
  ];
  const rows = fixtureRows.map(([id, modality, block, firstKey, value]) => {
    const key = [firstKey, 0];
    const logit = query.reduce((sum, coordinate, i) => sum + coordinate * key[i], 0) / Math.sqrt(headDim);
    return {id, modality, block, key, value, logit, kept: true};
  });
  const denseDenominator = rows.reduce((sum, row) => sum + Math.exp(row.logit), 0);
  const denseProbabilities = rows.map(row => Math.exp(row.logit) / denseDenominator);
  const dense = {denominator: denseDenominator, logDenominator: Math.log(denseDenominator), ...rowStatistics(rows, denseProbabilities)};
  let scoreSummary = null;
  if (caseId === 'prune_video') rows.find(row => row.id === 'V:1').kept = false;
  if (caseId === 'pooled_score') {
    const candidateBlocks = ['V:A', 'V:B'].map(id => {
      const candidates = rows.filter(row => row.block === id);
      const meanKey = query.map((_, i) => candidates.reduce((sum, row) => sum + row.key[i], 0) / candidates.length);
      const pooledLogit = query.reduce((sum, coordinate, i) => sum + coordinate * meanKey[i], 0) / Math.sqrt(headDim);
      return {id, rowIds: candidates.map(row => row.id), pooledLogit,
        proxyMass: candidates.length * Math.exp(pooledLogit),
        trueMass: candidates.reduce((sum, row) => sum + Math.exp(row.logit), 0)};
    });
    const proxyBest = candidateBlocks.reduce((best, block) => block.proxyMass > best.proxyMass ? block : best).id;
    const exactBest = candidateBlocks.reduce((best, block) => block.trueMass > best.trueMass ? block : best).id;
    candidateBlocks.forEach(block => {
      block.selectedByProxy = block.id === proxyBest;
      block.selectedByExact = block.id === exactBest;
    });
    rows.forEach(row => { row.kept = row.modality !== 'video' || row.block === proxyBest; });
    scoreSummary = {candidateBlocks, selectedBlockIds: [proxyBest], exactBestBlockIds: [exactBest], fineAttentionUsesOriginalKeys: true,
      explanation: '均值 key 的点积只给出平均 logit；2·exp(mean logit) 不等于该块 exp(logit) 之和。选块后仍用原 key/value，不把摘要作为新 token。'};
  }
  const keptDenominator = rows.reduce((sum, row) => sum + (row.kept ? Math.exp(row.logit) : 0), 0);
  const independent = caseId === 'drop_source_mass';
  const modalityMass = Object.fromEntries(['context', 'audio', 'video'].map(modality => [modality,
    rows.filter(row => row.kept && row.modality === modality).reduce((sum, row) => sum + Math.exp(row.logit), 0)]));
  const probabilities = rows.map(row => row.kept ? Math.exp(row.logit) / (independent ? modalityMass[row.modality] : keptDenominator) : 0);
  const current = {
    denominator: independent ? null : keptDenominator,
    logDenominator: independent ? null : Math.log(keptDenominator),
    ...rowStatistics(rows, probabilities),
  };
  rows.forEach((row, i) => { row.denseProb = denseProbabilities[i]; row.currentProb = probabilities[i]; });
  return {
    scope: '单查询、二维 head、标量 V 的可复算教学 fixture；不是 H3 模型输出或性能实测。',
    evidence: 'source-independent-arithmetic-witness', case: caseId, title: descriptor.label,
    description: descriptor.description, query, headDim, rows, dense, current,
    delta: {audioShare: current.audioShare - dense.audioShare, output: current.output - dense.output,
      keptAudioEdges: rows.filter(row => row.modality === 'audio' && row.kept).length,
      keptVideoEdges: rows.filter(row => row.modality === 'video' && row.kept).length},
    scoreSummary,
  };
}

function rotatePair([a, b], angle) {
  return [a * Math.cos(angle) - b * Math.sin(angle), a * Math.sin(angle) + b * Math.cos(angle)];
}

/** A constant-RMS content field still couples the time and spatial axes.
 * Coordinates are written as contiguous pairs for this 4D example; this is
 * not the actual H3 rotate-half feature index map. */
export function axisCouplingCounterexample() {
  const query = [Math.SQRT2, 0, Math.SQRT2, 0];
  const grid = {t: [0, Math.PI / 3], x: [0, Math.PI / 3]};
  const rows = [];
  const matrix = grid.t.map(t => grid.x.map(x => {
    const keyBeforeNorm = [Math.SQRT2 * Math.cos(x), Math.SQRT2 * Math.sin(x), Math.SQRT2, 0];
    const rms = Math.sqrt(keyBeforeNorm.reduce((sum, value) => sum + value * value, 0) / 4);
    const keyAfterNorm = keyBeforeNorm.map(value => value / rms);
    const rotatedKey = [...rotatePair(keyAfterNorm.slice(0, 2), t), ...rotatePair(keyAfterNorm.slice(2), x)];
    const logit = query.reduce((sum, value, i) => sum + value * rotatedKey[i], 0) / 2;
    rows.push({t, x, keyBeforeNorm, rms, keyAfterNorm, rotatedKey, logit, analyticLogit: Math.cos(t + x) + Math.cos(x)});
    return logit;
  }));
  const mixed = values => values[1][1] - values[1][0] - values[0][1] + values[0][0];
  const controlMatrix = grid.t.map(t => grid.x.map(x => Math.cos(t) + Math.cos(x)));
  return {
    scope: '四维、两个旋转轴的构造性数学反例；不是 H3 激活样本。',
    formula: 'κ(x)=√2(cos x,sin x,1,0); L(t,x)=cos(t+x)+cos x',
    query, queryRms: Math.sqrt(query.reduce((sum, value) => sum + value * value, 0) / 4),
    grid, rows, matrix, mixedDifference: mixed(matrix),
    separableControl: {formula: 'L₀(t,x)=cos t+cos x', matrix: controlMatrix, mixedDifference: mixed(controlMatrix)},
    note: 'RMS 恒为 1，采用 epsilon=0 的数学归一化。正 epsilon 只引入共同常数因子，不会消除混合项。旋转轴分组并未约束内容向量的坐标依赖。',
  };
}
