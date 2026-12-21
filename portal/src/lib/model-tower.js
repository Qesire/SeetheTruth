// Read-only, source-pinned architecture descriptions. No model execution or
// activation trace is produced by this navigation module.
const wanRoot = 'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/';
const h3Root = 'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/';
const wanSource = wanRoot + 'modules/model.py';
const h3Source = h3Root + 'models/transformers/transformer_minimax_h3.py';

export const MODELS = {
  wan: {
    id: 'wan', title: 'Wan2.2 I2V A14B', shortTitle: 'Wan · 40 层', layers: 40,
    hidden: 5120, heads: 40, headDim: 128, ffnWidth: 13824,
    parameterPrefix: 'blocks', sourceUrl: wanSource,
    experts: [{id: 'high', title: '高噪声专家'}, {id: 'low', title: '低噪声专家'}],
    foundation: [
      {title: '照片与文字各自编码', body: '照片加零帧进入 Wan2.1 VAE；UMT5-XXL 的 24 层 encoder 编码提示词。文字不参加视频 patch 投影。'},
      {title: '选择本次前向的整套专家', body: '时间决定使用高噪声或低噪声的一整套 40 层，包括该专家自己的输入投影、输出头与调制参数。'},
      {title: '由所选专家执行入口投影', body: '16 通道当前 latent、4 通道掩码、16 通道照片 latent 合成 36 通道，再由 1×2×2 卷积 patch 映到每行 5120 维。当前专家将 4096 维文本投影为 5120 维，并生成六组时间调制。'},
    ],
    roof: [
      {title: '输出头还原潜视频速度', body: '第 40 层输出经末端 LayerNorm、两组时间调制和 5120→64 投影，unpatchify 得到 16 通道预测。'},
      {title: '采样器把新 latent 送回入口', body: '原版条件与无条件前向经 CFG 合成后由采样器更新；四步蒸馏讲义使用其自己的关闭 CFG 调度。新一步重新做 patch 投影。'},
      {title: '最终 VAE 解码', body: '结束去噪后才将 latent 交给视频解码器。卷积与空间注意力会继续混合邻域；DiT 末层的单行变化未必只影响一个像素块。'},
    ],
  },
  h3: {
    id: 'h3', title: 'MiniMax-H3 · FL2VA', shortTitle: 'H3 · 50 层', layers: 50,
    hidden: 5376, heads: 56, headDim: 128, ffnWidth: 14336,
    parameterPrefix: 'transformer_blocks', sourceUrl: h3Source,
    foundation: [
      {title: '条件编码器形成 5120 维行', body: 'Qwen3-VL 的视觉与文本栈形成条件序列；此实现取 hidden_states[50]。它与主干的 50 层采用不同的编号和参数。'},
      {title: '两层条件精炼', body: 'context_embedder 将 5120 维变为 5376 维；refiner_blocks.0、.1 各做 RMSNorm、注意力、残差和 SwiGLU、残差，最后 RMSNorm。'},
      {title: '媒体投影与原坐标装配', body: '视频 24 通道经 1×2×2 patch 成为 96 维，音频每声道每时刻为 32 维，各投影到 5376 维。原行索引、模态 tag、时间索引及三轴位置随行进入主塔。'},
    ],
    roof: [
      {title: '共享末端归一化与两种读出', body: '第 50 层输出的 norm_out 按时间索引调制；视频头 5376→96、音频头 5376→32。该 Diffusers 实现先对所有行做两个头，再选择对应媒体行。'},
      {title: '两个目标状态继续去噪', body: '视频与音频采样器更新各自的目标 latent；下一步从入口重建隐藏序列。条件行在本次前向里的变化不直接作为下次条件输入。'},
      {title: '视频与立体声分别解码', body: '视频解码器另有 36 层 ViT。音频解码器按左右声道独立处理共用权重的 mono latent，再拼回立体声。'},
    ],
  },
};

const op = (id, title, reads, writes, body, formula, sourceUrl) => ({id,title,reads,writes,body,formula,sourceUrl});

function checkedModel(modelId, index) {
  const model = MODELS[modelId];
  if (!model) throw new RangeError('Unknown model: ' + modelId);
  if (!Number.isInteger(index) || index < 0 || index >= model.layers) throw new RangeError('Layer index outside ' + modelId + ' tower: ' + index);
  return model;
}

export function describeFloor(modelId, index, expert = 'high') {
  const m = checkedModel(modelId, index);
  if (modelId === 'wan' && !m.experts.some(e => e.id === expert)) throw new RangeError('Unknown Wan expert: ' + expert);
  const scope = modelId === 'wan' ? (expert === 'high' ? 'high_noise_model' : 'low_noise_model') + '.blocks.' + index : 'transformer_blocks.' + index;
  const r = 'r^(' + index + ')';
  const next = 'r^(' + (index + 1) + ')';
  const common = {
    title: '第 ' + (index + 1) + ' 层 · block ' + index,
    input: r + '：' + (modelId === 'wan' ? 'N 个视频 token' : 'S 个条件与媒体 token') + '，每行 ' + m.hidden + ' 维。',
    output: next + '：行身份、原位置与隐藏宽度保持；每行内容经过本层更新。',
    parameterScope: scope, sourceUrl: m.sourceUrl,
    next: index === m.layers - 1
      ? '这一层后进入输出头。下一次去噪从更新后的目标 latent 重建入口隐藏行，层号回到 0。'
      : '下一层 ' + m.parameterPrefix + '.' + (index + 1) + ' 用自己的权重重新产生 Q/K/V；它能读取本层 FFN 写回后的行。',
  };
  if (modelId === 'wan') return {...common,
    body: index === 0
      ? '在固定本步 latent 的比较中，车头行的首层自注意力尚未直接读取当前文本。稍后的 cross-attention 才把文字写入这一层；从下一层起，这份写回可以再次经视频自注意力传播。'
      : '车头行已带着之前各层留下的写回来到这里。本层仍执行相同的算子顺序，所用参数和输入状态属于 block ' + index + '，不能由层号单独判断它在识别哪类内容。',
    operators: [
      op('norm-sa','1 · 归一化与读取前调制',r + ' 与当前时间嵌入','自注意力输入 u', 'LayerNorm 按每行 5120 个通道计算统计量。时间表与本层 modulation 相加，产生 SA 和 FFN 各自的 shift、scale、gate。','u=(1+s_sa)⊙LN(r)+b_sa',wanSource),
      op('qkv','2 · 投影 Q/K/V 与 QK 归一化','本层的 u','40 个头，每头 128 维的 Q/K/V','Wan 在拆头之前对 5120 维 Q、K 做 RMSNorm；V 不经过 QK 归一化。三个带偏置投影均属于当前 block。','Q=reshape(RMSNorm(uW_Q+b_Q)); K 同理；V=reshape(uW_V+b_V)',wanSource),
      op('rope','3 · 按原视频位置旋转','Q/K 与原 t、h、w 索引','保持每个 token 原位置关系的 Q̃/K̃','三维 RoPE 作用于 Q/K。展平后的地址负责找到这一行，原网格坐标负责决定其相位。','L_ij=〈R(p_i)q_i,R(p_j)k_j〉/√128',wanSource),
      op('sa','4 · 从本层旧视频行读取','所有允许的视频 Key 和 Value','每行的自注意力输出','车头、灯杆和路面的位置共同进入视频 softmax。所有 Query 都读取本次写回之前的 K/V；它们不能在同一个 attention 中再读到邻居刚写出的结果。','a_i=Σ_j softmax(L_i)_j v_j',wanSource),
      op('res-sa','5 · 写回自注意力','各头输出与本层旧残差','中间状态 r_a','拼接各头，经输出投影和时间 gate 写回。旧行沿残差旁路保留。','r_a=r+g_sa⊙(W_O a+b_O)',wanSource),
      op('cross','6 · 读取这句话','LN3(r_a) 的 Q；固定文本投影的 K/V','文本写回后的 r_c','文本 cross-attention 使用自己的 Q/K/V/O 和分母；此路径没有视频 RoPE。文本行保持条件身份，不接受视频向文本的隐藏写回。','r_c=r_a+CA(LN3(r_a),C)',wanSource),
      op('ffn','7 · 在每行内改写通道','时间调制后的 LN2(r_c)','13824 维激活压回 5120 维','本层 ffn.0 扩宽，GELU(tanh) 非线性处理，ffn.2 压回。此处没有 token 轴归约；当前行已包含前面注意力读来的信息。','f=W_2 GELU(W_1((1+s_ff)⊙LN(r_c)+b_ff)+b_1)+b_2',wanSource),
      op('res-ffn','8 · 留给下一层的新状态','r_c、FFN 输出与时间 gate',next,'下一层在图中位于本层上方。末层写回则直接交给输出头。',next+'=r_c+g_ff⊙f',wanSource),
    ]};
  return {...common,
    body: index === 0
      ? '第一次联合读取时，视频、声音和条件行已经在同一份输入里。车头行从这一层起就有读取喇叭行的结构路径；路径是否重要，需要实际权重或干预实验判断。'
      : '车头行与喇叭行分别带着先前写回来到 block ' + index + '。本层重新决定它们如何共同分配注意力质量；共享算子并不意味着跨层复用同一套权重。',
    operators: [
      op('adaln','1 · 按本行模态和时间调制',r+'、token_tags、timestep_indices','本层已调制的注意力输入 u','先做逐行 RMSNorm，再用本层 2688→96768 的 AdaLN 投影取六组调制。索引为 timestep_indices×3+token_tags。','u_i=(1+s_{t_i,m_i})⊙RMSNorm(r_i)+b_{t_i,m_i}',h3Source),
      op('qkv','2 · 跨模态共享投影并拆成 56 个头','所有模态的 u','每行各 7168 维 Q/K/V','Q、K、V 各有一组 5376→7168 的投影参数，各模态共用这三组参数。拆头后分别对每头的 128 维 Q、K 做 RMSNorm。','56 × 128 = 7168，残差宽度为 5376',h3Source),
      op('rope','3 · 带着原三轴坐标进入读取','Q/K 与 position_ids','旋转后的 Q̃/K̃','每头 96 维旋转、32 维保留；时间、高度、宽度各使用 16 个旋转平面。左右声道和视频共用原位置规则。','L_ij=〈R(p_i)q_i,R(p_j)k_j〉/√128',h3Source),
      op('joint','4 · 在同一分母中读取各模态','本层旧条件、视频和音频 K/V','每个 Query 的联合读出','视频 Query 的视频、音频和条件边共同归一化。删去视频边即使留下原音频 logits，也会改变音频的归一化份额。','o_i=(U_text+U_video+U_audio)/(Z_text+Z_video+Z_audio)',h3Source),
      op('res-attn','5 · 按本行 gate 写回','拼接的 7168 维读出和旧残差','r_a：每行 5376 维','共享输出投影 7168→5376 后，按本行模态与时间 gate 写回。各 Query 的新结果在下一层才变成可供其他 Query 读取的新 K/V。','r_a=r+g_attn⊙W_O(o)',h3Source),
      op('ffn','6 · 共享 SwiGLU 在每行生成新特征','重新 RMSNorm 并调制的 r_a','14336 维乘积特征压回 5376 维','ff.net.0.proj 同时产生两路各 14336 维的值与门，逐元素相乘后由 ff.net.2 压回。FFN 的参数跨模态共享；本层的输入与 gate 按模态区分。','f=W_down(value⊙SiLU(gate))',h3Source),
      op('res-ffn','7 · 把改写交给下一层','r_a 与 FFN 分支',next,'喇叭行在这里改变，车头行不会在本层 FFN 内再次读取它。下一层的 joint attention 才提供新的一次跨行传播。',next+'=r_a+g_ff⊙f',h3Source),
    ]};
}

// Dependency labels concern the target VIDEO row at fixed layout and current
// input latent. Earlier sampling steps may have carried conditions in x.
export function dependencyAt(modelId, index, stage = 'attention-input') {
  checkedModel(modelId, index);
  if (!['attention-input','after-attention','after-cross','after-ffn'].includes(stage)) throw new RangeError('Unknown stage');
  if (modelId === 'wan') return {
    directCurrentText: index > 0 || stage === 'after-cross' || stage === 'after-ffn',
    targetAudio: false,
    nextLayerCanReadThisFFN: index < 39,
    sameAttentionReadsNewNeighbor: false,
  };
  const jointRead = index > 0 || stage !== 'attention-input';
  return {directCurrentText: jointRead, targetAudio: jointRead, nextLayerCanReadThisFFN: index < 49, sameAttentionReadsNewNeighbor: false};
}
