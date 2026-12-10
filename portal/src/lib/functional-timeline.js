export const phaseNames = ['准备输入', '倒数第二步', '最后一步', '交付结果'];

export const stages = [
  { id: 'condition', phase: 0, label: '编码条件', result: '得到提示或参考的表示，记下模态、坐标和条件行。', reads: [] },
  { id: 'state', phase: 0, label: '接收前面的去噪状态', result: '取到当前音视频 latent 和本轮噪声步。首轮的状态由条件和噪声初始化。', reads: [] },
  { id: 'jointEarly', phase: 1, label: '运行共享主干', result: '音频和视频在同一次前向中交换信息。', reads: ['condition', 'state'] },
  { id: 'videoNext', phase: 1, label: '更新视频状态', result: '把视频预测交给视频采样器，得到末步要读的视频 latent。', reads: ['jointEarly', 'state'] },
  { id: 'audioNext', phase: 1, label: '更新音频状态', result: '把音频预测交给音频采样器，下一步的画面仍可能用到这份音频 latent。', reads: ['jointEarly', 'state'] },
  { id: 'jointFinal', phase: 2, label: '准备末层的共同读集', result: '运行末步主干到最后一层，保留各模态的 K/V 供目标行读取。', reads: ['condition', 'videoNext', 'audioNext'] },
  { id: 'videoQueries', phase: 2, label: '计算末层视频 Query 行', result: '用目标视频 Query 读取共同的 K/V，得到视频输出头所需的行。', reads: ['jointFinal'] },
  { id: 'audioQueries', phase: 2, label: '计算末层音频 Query 行', result: '用目标音频 Query 读取共同的 K/V，得到音频输出头所需的行。', reads: ['jointFinal'] },
  { id: 'videoFinal', phase: 2, label: '得出最终视频 latent', result: '视频头给出预测，视频采样器只更新目标行。', reads: ['videoQueries', 'videoNext'] },
  { id: 'audioFinal', phase: 2, label: '得出最终音频 latent', result: '音频头给出预测，音频采样器只更新目标行。', reads: ['audioQueries', 'audioNext'] },
  { id: 'frames', phase: 3, label: '解码画面', result: '视频解码器把最终视频 latent 变回帧。', reads: ['videoFinal'] },
  { id: 'waveform', phase: 3, label: '解码声音', result: '音频解码器把最终音频 latent 变成波形。', reads: ['audioFinal'] },
  { id: 'mux', phase: 3, label: '合成带声视频', result: '将视频帧和音频波形按时码封装。', reads: ['frames', 'waveform'] },
];

export const outputs = {
  mux: { label: '带声视频', explanation: '画面与波形都要交付，所以两种终端预测都有消费者。' },
  frames: { label: '只交付画面', explanation: '倒数第二步的音频状态仍要进入末层 K/V。末层音频 Query 的结果没有消费者。' },
  waveform: { label: '只交付声音', explanation: '倒数第二步的视频状态仍要进入末层 K/V。末层视频 Query 的结果没有消费者。' },
};

const readsById = new Map(stages.map(stage => [stage.id, stage.reads]));

export function requiredStages(output) {
  const required = new Set();
  const pending = [output];
  while (pending.length) {
    const id = pending.pop();
    if (required.has(id)) continue;
    const reads = readsById.get(id);
    if (!reads) throw new Error('Unknown dependency: ' + id);
    required.add(id);
    pending.push(...reads);
  }
  return required;
}
