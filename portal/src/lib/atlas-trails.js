// An article's landmarks are a subsequence of the model clock. They are
// navigation targets, never extra dependency edges or runtime telemetry.
export function trailFor(tree, key) {
  const wan = tree.model === 'wan';
  const { step, layer, clock, spec } = tree;
  const last = spec.calls - 1;
  const top = spec.layers - 1;
  const points = [];
  function mark(id, hint, k = step, l = layer) {
    const index = clock.indexOf(id, k, l);
    if (index < 0 || index <= (points.at(-1)?.index ?? -1)) throw Error('文章时序错误 ' + key + '/' + id);
    points.push({ id, hint, index, step: k, layer: l, title: tree.records.get(id).label });
  }
  switch (key) {
    case 'reuse':
      if (wan) {
        mark('t526', '这份文字在请求开始时编码。观察此处的逻辑序号。');
        mark('text', '第二次预测仍由高噪声专家映射这份文字。', 1, 0);
        mark('crossk', '本层用独立的参数构造文字键。', 1, 0);
        mark('text', '第三次切换到低噪声专家。原编码相同，文字映射已经换了一组参数。', 2, 0);
      } else {
        mark('lang49', '这里保存 hidden_states[50]。看输出如何分给后层和条件端口。');
        mark('finalText', '图文编码走到了末端。此处的归一化结果没有交给生成主干。');
        mark('condition', '循箭头回看，实际生产者仍是第 49 号块。');
        mark('refined', '精炼在本次预测中执行。下一轮会重新读取原条件。');
      }
      break;
    case 'address':
      mark('position', '先记录原网格坐标。只改存放顺序时要随行搬运这份地址。');
      mark('qrope', wan ? '拆头后的查询按三个轴旋转。' : '每头 128 维中，96 维随位置旋转。');
      mark('krope', '键用自己的原位置。查询与键的相对相位进入点积。');
      mark('scores', '比较旋转后的查询和键，尚未做逐行归一化。');
      mark('context', '值的行序必须和权重的列序对应。');
      break;
    case 'projection':
      mark(wan ? 'patchConv' : 'video', '入口先把局部块投到残差宽度。这里的输入轴是分块内容。');
      mark('context', '固定一个查询，依次拼接所有头的读取结果。');
      mark('out', wan ? '同宽投影可能丢失方向。是否满秩需要检查权重。' : '从 7168 维回到 5376 维，至少 1792 个线性独立的方向落在核里。');
      mark('gate', '只改投影输入时，固定的写回门还会逐通道缩放差值。');
      break;
    case 'norm':
      mark('residual', '先给层入口的一整行加上相同的偏移。');
      mark('norm', wan ? '行均值同样增加。中心化后，公共偏移消失。' : '这里保留均值。公共偏移一般会改变标准化结果。');
      if (wan) mark('qnorm', '查询先在整条 5120 维投影上做 RMSNorm。');
      mark('qheads', wan ? '完整查询归一化之后才拆成 40 个头。' : '先把查询拆成 56 个头。');
      if (!wan) mark('qnorm', '每头用自己的 128 维特征计算分母。');
      mark('afterSelf', '旧残差绕过了归一化。沿另一条入边回到层入口。');
      break;
    case 'mass':
      mark('scaled', '取一个查询的缩放分数，每头独立计算。');
      mark('prob', wan ? '本次只给视频自注意力的键分配权重。' : '各模态共享分母。删去一个视频键会改变剩余键的份额。');
      mark('context', '同一份概率乘上每个值，求和后才得到读出。');
      if (wan) {
        mark('afterSelf', '先把自注意力的结果写回，后续文字查询使用新残差。');
        mark('crossprob', '现在计算文本分母，之前的视频键没有进入它。');
      } else mark('out', '声音的份额只解释读取过程的一部分。合头后还要经过投影。');
      break;
    case 'gate':
      mark('afterSelf', '先观察第一次门控残差。');
      if (wan) mark('afterCross', '文字读取直接加回，这一步的输出才是前馈旁路。');
      else mark('act', '中间特征的乘法发生在下投影之前，和写回门处在不同空间。');
      mark('down', '分支已经回到主干宽度，关掉写回门不会倒过来改变它。');
      mark('ffgate', '把这个门设为零，分支对出口的贡献随之消失。');
      mark('afterFFN', '出口此时等于前馈入口的残差。');
      break;
    case 'relay': {
      const l = Math.min(layer, top - 1);
      mark('afterFFN', '在这一层出口只替换一行，其他行保持原值。', step, l);
      mark('residual', '下一层收到这份写回。两层的参数路径已经不同。', step, l + 1);
      mark('q', '看另一行的查询。到这里为止，它还没有读取被替换的行。', step, l + 1);
      mark('k', '被替换的行已经可以产生不同的键。', step, l + 1);
      mark('context', '接收行在这里合并值向量。掩码和权重决定实际影响。', step, l + 1);
      mark('final', '走完剩余主干层后，最后一次交接通向输出头。', step, top);
      break;
    }
    case 'advance': {
      const k = Math.min(step, last - 1);
      mark('clock', '这次调用在区间的起点计算速度。', k, 0);
      mark('vout', '当前输出是视频速度，下一步还要读取旧潜变量。', k, top);
      if (!wan) mark('targetV', '视频更新范围排除了给定的关键帧条件。', k, top);
      mark('nextV', '按视频时间间隔写回目标状态。', k, top);
      if (!wan) mark('nextA', '音频有自己的步长。两份速度都来自更新前的状态。', k, top);
      mark(wan ? 'concat' : 'video', '下一轮从更新后的视频重新开始。', k + 1, 0);
      if (!wan) mark('audio', '音频输入只接手上一轮的音频目标。', k + 1, 0);
      break;
    }
    case 'support':
      mark('nextV', '最后一次视频写回之后，才进入解码。', last, top);
      if (!wan) mark('nextA', '声音沿独立的声道解码支路输出。', last, top);
      mark(wan ? 'decode0' : 'unpack', '先检查通道和网格的还原约定。', last, top);
      if (wan) {
        mark('decode4', '同一时间平面内的远处位置可以直接互读。', last, top);
        mark('decode9', '上采样还会使用时间缓存，保留过去的特征。', last, top);
      } else {
        mark('mono', '左右声道作为两份样本，共用同一个单声道解码器。', last, top);
        mark('pixels', '36 层视频解码完成后，还要拼装像素块并处理重叠区。', last, top);
      }
      mark('rgb', '这里得到画面。可达范围只能限定影响的上界。', last, top);
      break;
    default: throw Error('未登记的数学结构 ' + key);
  }
  return points;
}
