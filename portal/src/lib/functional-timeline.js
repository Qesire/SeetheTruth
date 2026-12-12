export const phases = ['本步入口', '构造共享输入', 'Transformer 前向', '采样器写回', '下一步首次读取'];

const allNodes = [
  { id: 'coords', phase: 0, label: '位置坐标 position_ids', detail: '每行有时间、高度、宽度三个坐标。', reads: [] },
  { id: 'layout', phase: 0, label: '行布局', detail: '序列长度、模态标签、各模态行索引与条件前缀长度。', reads: [] },
  { id: 'text', phase: 0, label: '提示词表示', detail: '读取本次请求的 prompt_embeds。', reads: [] },
  { id: 'videoIn', phase: 0, label: '本步视频 latent', detail: '读取当前视频行，含条件前缀（若有）。', reads: [] },
  { id: 'audioIn', phase: 0, label: '本步音频 latent', detail: '读取当前音频行，含参考前缀（若有）。', reads: [] },
  { id: 'videoClock', phase: 0, label: '视频采样器位置', detail: '视频采样器的当前或初始步索引。', reads: [] },
  { id: 'audioClock', phase: 0, label: '音频采样器位置', detail: '音频采样器的当前或初始步索引。', reads: [] },
  { id: 'videoGrid', phase: 0, label: '视频时间表', detail: '循环的 timesteps 及视频噪声网格。', reads: [] },
  { id: 'audioGrid', phase: 0, label: '音频时间表', detail: 'audio_timesteps 与音频噪声网格。', reads: [] },
  { id: 'plan', phase: 0, label: '本步的逐行时间计划', detail: '读取预先编排的 row_timestep_plan[k]。计划用到时间表与行布局。', reads: ['layout', 'videoGrid', 'audioGrid'] },
  { id: 'rope', phase: 1, label: 'RoPE 旋转系数', detail: 'rope(position_ids) 生成 cos/sin。', reads: ['coords'] },
  { id: 'packed', phase: 1, label: '打包序列 H₀', detail: '投影视频与音频，细化文本表示，再按行索引写到共同缓冲区。', reads: ['videoIn', 'audioIn', 'text', 'layout'] },
  { id: 'modulation', phase: 1, label: '时间嵌入和 AdaLN 行索引', detail: '生成 temb。AdaLN 行地址等于时间索引乘模态数，再加模态标签。', reads: ['plan', 'layout'] },
  { id: 'qk', phase: 2, label: '第一层旋转后的 Q/K', detail: '由 AdaLN 后的隐藏行投影并归一化，再应用 RoPE。', reads: ['packed', 'modulation', 'rope'] },
  { id: 'value', phase: 2, label: '第一层的 V', detail: '由同一份 AdaLN 后的隐藏行投影得到。', reads: ['packed', 'modulation'] },
  { id: 'attention', phase: 2, label: '第一层注意力输出', detail: '用非因果、无掩码的共享注意力读取整个序列。', reads: ['qk', 'value'] },
  { id: 'hidden', phase: 2, label: '最终归一化隐藏行', detail: '完成残差和 FFN 后继续跑后续层，最后执行逐行输出归一化。', reads: ['attention', 'packed', 'modulation', 'rope'] },
  { id: 'videoPred', phase: 2, label: '本步视频速度', detail: 'proj_out 投影后按 video_indices 取行。', reads: ['hidden', 'layout'] },
  { id: 'audioPred', phase: 2, label: '本步音频速度', detail: 'audio_proj_out 投影后按 audio_indices 取行。', reads: ['hidden', 'layout'] },
  { id: 'videoNext', phase: 3, label: '视频采样写回', detail: '视频采样器更新生成行与采样索引。条件行保留原值。', reads: ['videoIn', 'videoPred', 'videoClock', 'videoGrid', 'layout'] },
  { id: 'audioNext', phase: 3, label: '音频采样写回', detail: '音频采样器更新生成行与采样索引。参考行保留原值。', reads: ['audioIn', 'audioPred', 'audioClock', 'audioGrid', 'layout'] },
  { id: 'followingVideo', phase: 4, label: '下一步视频速度', detail: '再次运行共享前向，使用两份新 latent 与 row_timestep_plan[k+1]。前向直接读取 latent，采样器的新位置留给下一次写回。', reads: ['videoNext', 'audioNext', 'text', 'layout', 'coords', 'videoGrid', 'audioGrid'] },
];

const byId = new Map(allNodes.map(node => [node.id, node]));
export const nodes = allNodes.map(node => ({ ...node, inputNames: node.reads.map(id => byId.get(id).label) }));

export const cuts = {
  rope: { label: '得到本步 RoPE 系数', results: ['rope'], explanation: '坐标足以生成旋转系数。各模态的 latent 还用不到。' },
  value: { label: '得到第一层 V', results: ['value'], explanation: 'V 读经过时间调制的隐藏行。RoPE 系数只送到 Q/K。' },
  attention: { label: '得到第一层注意力输出', results: ['attention'], explanation: '注意力要读 Q、K、V。默认实现允许目标行访问整个打包序列。' },
  videoPred: { label: '得到本步视频速度', results: ['videoPred'], explanation: '共享主干仍读本步音频 latent。视频速度不读取音频输出头或任一采样写回。' },
  videoNext: { label: '更新本步视频 latent', results: ['videoNext'], explanation: '视频写回直接读取旧视频 latent 和视频速度。图外的音频写回将在下一步重新进入依赖。' },
  checkpoint: { label: '得到可续跑的本步状态', results: ['videoNext', 'audioNext'], explanation: '固定请求条件与时间表后，两份写回共同提供下一步的 latent 与采样位置。' },
  followingVideo: { label: '得到下一步视频速度', results: ['followingVideo'], explanation: '回溯跨过了一次采样。下一步的视频预测会重新读取本步写出的音频 latent。' },
};

export const initialCut = 'videoNext';

export function requiredNodes(ids, graph = byId) {
  const required = new Set();
  const pending = [...ids];
  while (pending.length) {
    const id = pending.pop();
    if (required.has(id)) continue;
    const node = graph.get(id);
    if (!node) throw new RangeError('Unknown dependency: ' + id);
    required.add(id);
    pending.push(...node.reads);
  }
  return required;
}
