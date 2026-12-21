import h3 from '../data/model-towers/h3.json' with { type: 'json' };
import wan from '../data/model-towers/wan.json' with { type: 'json' };


const hs = h3.source;
// Read both ends from the same pinned injection table. The code indexes
// blocks from zero, while bookmarks and section headings count from one.
const deepstackTargets = new Map(h3.conditioner.text.floors
  .filter(f => Number.isInteger(f.deepstackInjection))
  .map(f => [f.deepstackInjection, f.index]));
function visualReadout(index) {
  const target = deepstackTargets.get(index);
  if (target == null) return '每层使用独立参数。图像行之间的读取由本层内容和权重决定。';
  return `视觉第 ${index + 1} 层经 deepstack_merger_list.${target} 读出 5120 维特征，在图文第 ${target + 1} 层之后加入图像行。`;
}
const visionFloors = h3.conditioner.vision.floors.map((f) => ({
  ...f, label: `视觉 block ${f.index} · 第 ${f.index + 1} 层`,
  deepstackTarget: deepstackTargets.get(f.index),
  input: f.index === 0 ? '照片经 patch embedding 与位置处理后的视觉行，宽 1152。' : `视觉 block ${f.index - 1} 的输出；每行 1152 维。`,
  operation: 'LayerNorm → 16 头视觉注意力 → 残差相加；LayerNorm → 1152→4304→1152 的 GELU MLP → 残差相加。',
  output: f.index === 26 ? '最终 merger 将相邻 2×2 视觉行合并并投影到 5120 维，填入图文序列的图像位置。' : `保留视觉行地址，交给视觉 block ${f.index + 1}。`,
  note: visualReadout(f.index),
  source: hs.qwenModel + '#L251-L275',
}));
const languageFloors = h3.conditioner.text.floors.map((f) => ({
  ...f, label: `图文 block ${f.index} · 第 ${f.index + 1} 层${f.index === 49 ? ' · H3 条件读出' : ''}`,
  input: f.index === 0 ? '宽 5120 的文字嵌入与已填入的图像特征。' : `图文 block ${f.index - 1} 的残差输出，宽 5120。`,
  operation: 'RMSNorm → 因果 GQA 注意力（64 个 Q 头、8 个 K/V 头，每头 128；Q/K 归一化和多模态 RoPE）→ 残差相加；RMSNorm → 25600 维 SwiGLU → 残差相加。',
  output: f.index === 49 ? 'outputs.hidden_states[50] 在这里被选为 H3 的 5120 维图文条件。' : f.index === 63 ? '最终 RMSNorm 产生条件模型的末层输出；当前 H3 端口采用先前保存的 hidden_states[50]。' : `继续交给图文 block ${f.index + 1}。`,
  note: Number.isInteger(f.deepstackInjection)
    ? `图文第 ${f.index + 1} 层之后，把视觉第 ${f.deepstackInjection + 1} 层（源码索引 ${f.deepstackInjection}）的 DeepStack 特征加入图像行。`
    : f.index > 49 ? '这一层继续计算，结果不会改写先前保存的 hidden_states[50]。' : f.index === 49 ? '该隐藏态处在原来的中间层位置。将整个模型直接截成 50 层会改变 final norm 的位置。' : '此处属于请求准备阶段的图文编码，生成视频与音频潜状态尚未进入这条栈。',
  source: f.index === 49 ? hs.encoders + '#L31-L97' : hs.qwenModel + '#L476-L519',
}));
const refinerFloors = h3.contextRefiner.floors.map((f) => ({
  ...f, label: `上下文 refiner ${f.index}`,
  input: f.index === 0 ? 'context_embedder 将图文条件从 5120 投影到 5376 维。' : 'refiner 0 的 5376 维上下文残差。',
  operation: 'RMSNorm → 上下文内部的全注意力（56×128，Q/K RMSNorm）→ 残差；RMSNorm → 14336 维 SwiGLU → 残差。此处采用普通 pre-norm，位置与噪声调制在后续生成主干中接入。',
  output: f.index === 0 ? '交给 refiner 1。' : '再经过 token_refiner.final_norm，按 text_indices 写入联合序列。',
  note: '固定 Diffusers forward 每次预测都调用这条支路。原始 prompt_embeds 在去噪循环中保持，refiner 输出也可据该条件讨论精确复用。',
  source: hs.trunk + '#L260-L324',
}));
const videoEncoderFloors = [{ index:'entry',label:'入口卷积',path:'vae.encoder.conv_in',input:'按 ImageNet 统计量归一化的 RGB 张量。',operation:'因果 3D 卷积，3→128；空间使用 reflect padding。',output:'进入 stage 0，保持当前时空网格。',source:hs.videoVae+'#L235-L242' }];
h3.visualEncoder.stages.forEach((s, i) => {
  const previous = i === 0 ? 128 : h3.visualEncoder.stages[i-1].outChannels;
  [0,1].forEach((r) => videoEncoderFloors.push({
    index:`${i}.r${r}`,label:`stage ${i} · ResNet ${r}`,path:`${s.path}.resnets.${r}`,
    input:`宽 ${r === 0 ? previous : s.outChannels} 的当前时空特征。`,
    operation:`逐时间平面的 GroupNorm32 → SiLU → 因果 Conv3D；再做 GroupNorm32 → SiLU → 因果 Conv3D，最后与旁路相加。${r === 0 && previous !== s.outChannels ? '旁路用 1×1×1 卷积改变通道宽度。' : ''}`,
    output:`宽 ${s.outChannels}，${r === 0 ? '交给同级 ResNet 1。' : s.spatialStride * s.temporalStride > 1 ? '交给本级降采样。' : i === 5 ? '交给编码输出归一化。' : `交给 stage ${i+1}。`}`,
    source:hs.videoVae+'#L83-L126',
  }));
  if (s.spatialStride * s.temporalStride > 1) videoEncoderFloors.push({index:`${i}.down`,label:`stage ${i} · 降采样`,path:`${s.path}.downsamplers.0`,input:`本级两个 ResNet 的输出，宽 ${s.outChannels}。`,operation:`3×3×3 因果卷积，时间 stride=${s.temporalStride}，空间 stride=${s.spatialStride}；空间 stride=2 时先补右边与下边。`,output:`通道保持 ${s.outChannels}，在缩小后的网格进入下一 stage。`,source:hs.videoVae+'#L129-L211'});
});
videoEncoderFloors.push(
  {index:'norm',label:'输出归一化与激活',path:'vae.encoder.norm_out',input:'stage 5 的 1024 通道特征。',operation:'逐时间平面 GroupNorm32，再做 SiLU。',output:'交给输出卷积。',source:hs.videoVae+'#L261-L276'},
  {index:'out',label:'生成后验统计量',path:'vae.encoder.conv_out',input:'1024 通道归一化特征。',operation:'因果 3D 卷积，1024→48。',output:'48 通道交给 quant_conv。',source:hs.videoVae+'#L261-L276'},
  {index:'quant',label:'后验投影',path:'vae.quant_conv',input:'48 通道统计量。',operation:'1×1×1 卷积，48→48；随后分为 24 维均值与 24 维 logvar，构造高斯后验。',output:'关键帧条件按固定种子采样，先转 FP16 再回 FP32，最后按通道归一化。',note:'单帧直接编码。多帧按 17 像素帧切块，所有编码块拼好后在总尾部移除 3 个潜帧。',source:hs.videoVae+'#L574-L610'}
);
const videoDecoderFloors = h3.videoDecoder.floors.map((f) => ({
  ...f,label:`视觉解码 block ${f.index} · 第 ${f.index + 1} 层`,
  input:f.index === 0 ? '反归一化的 24 通道潜变量经 post_quant_conv 和 24→2048 投影；每个潜体素一行，另有 4 个 register token 和 1 个零 token。' : `视觉解码 block ${f.index-1} 的 2048 维残差。`,
  operation:'RMSNorm → 32×64 头的非因果注意力（Q/K RMSNorm 与解码器自身 RoPE）→ 乘 scale1 后加残差；RMSNorm → SwiGLU → 乘 scale2 后加残差。',
  output:f.index === 35 ? 'LayerNorm 后投影为每行 3072=3×4×16×16 个像素值；取回原体素行并按对应地址拼装。' : `交给视觉解码 block ${f.index+1}。`,
  note:'这一套层按实际时空 tile/chunk 反复调用；后续还执行时间 padding 移除、重叠混合、尾部裁剪与空间 tile 混合。',
  source:hs.videoVae+'#L369-L502',
}));
const audioEncoderFloors = [{index:'entry',label:'波形入口',path:'audio_vae.encoder.block.0',input:'单声道 32 kHz 波形；右侧补到 800 样点的整数倍。',operation:'核大小 7 的 Conv1D，1→64。左右声道分别作为 batch 中的样本。',output:'进入第 0 个降采样 stage。',source:hs.audioVae+'#L268-L284'}];
h3.audioEncoder.stages.forEach((s) => {
  const p=`audio_vae.encoder.block.${s.index+1}`;
  s.residualDilations.forEach((d,r) => audioEncoderFloors.push({index:`${s.index}.r${r}`,label:`音频 stage ${s.index} · 残差 ${r}`,path:`${p}.block.${r}`,input:`宽 ${s.width/2} 的时间序列。`,operation:`Snake → 核大小 7、dilation=${d} 的卷积 → Snake → 1×1 卷积，最后加回残差。`,output:`仍为 ${s.width/2} 通道，保留当前时间长度。`,source:hs.audioVae+'#L222-L265'}));
  audioEncoderFloors.push({index:`${s.index}.down`,label:`音频 stage ${s.index} · 降采样`,path:`${p}.block.4`,input:`三个残差单元后，先经 ${p}.block.3 的 Snake 激活。`,operation:`卷积 stride=${s.stride}，通道 ${s.width/2}→${s.width}。`,output:`时间长度按本级 stride 缩小；${s.index === 4 ? '五级累计 hop=800，进入编码尾部。' : '交给下一级。'}`,source:hs.audioVae+'#L243-L281'});
});
audioEncoderFloors.push(
  {index:'tail',label:'编码尾部',path:'audio_vae.encoder.block.7',input:'audio_vae.encoder.block.6 的 Snake 输出，2048 通道。',operation:'核大小 3 的卷积，2048→2048。',output:'换成 [batch,潜时间,2048]，交给 pre_block。',source:hs.audioVae+'#L268-L284'},
  {index:'project',label:'因果注意力投影',path:'audio_vae.pre_block',input:'2048 维时间行。',operation:'LayerNorm 后生成 8 头 Q/K/V，做因果注意力，先对头取均值，再把剩余宽度平均池化到 32；与另一条归一化线性投影旁路相加，再经 GeGLU 残差。',output:'每个潜时间 32 维，交给后验投影。',source:hs.audioVae+'#L304-L386'},
  {index:'mean',label:'参考音频后验均值',path:'audio_vae.mean_proj',input:'32 通道潜时间序列。',operation:'1×1 Conv1D，32→32。',output:'参考音频路径采用该均值，按通道归一化后排成参考音频行。',source:hs.audioVae+'#L583-L621'},
  {index:'logs',label:'后验 log-scale 支路',path:'audio_vae.logs_proj',input:'与 mean_proj 相同的 32 通道序列。',operation:'1×1 Conv1D，32→32，生成后验 log-scale。',output:'Diffusers encode 返回包含 mean/logs 的后验；当前参考路径取 mode，使用均值。',source:hs.audioVae+'#L605-L621'}
);
const audioDecoderFloors = h3.audioDecoder.stages.map((s) => ({
  index:s.index,label:`BigVGAN stage ${s.index} · 时间放大 ${s.rate} 倍`,path:s.path,
  input:s.index === 0 ? '32→2048 的 dec_in_proj 与 2048→1024 的 conv_pre 输出。' : `上一级 ${s.widthOut*2} 通道特征。`,
  operation:`转置卷积将时间放大 ${s.rate} 倍，通道 ${s.widthOut*2}→${s.widthOut}。随后按源码循环，依次用同一份输入调用 decoder.resblocks.${s.index*3}、.${s.index*3+1}、.${s.index*3+2}，核大小分别为 3、7、11；每条 AMP 分支依次使用 dilation 1、3、5，每次由两段抗混叠 SnakeBeta 激活与卷积构成残差更新。每返回一条分支就累计，最后除以 3。`,
  output:s.index === 6 ? '8 通道经过 activation_post 与 conv_post（8→1），裁到 [-1,1]；两个 batch 样本还原为左右声道。' : `${s.widthOut} 通道交给下一级。`,
  note:'七级总上采样倍率为 800，40 Hz 潜时间序列展开为 32 kHz 波形。左右声道使用同一组参数分别解码。',
  source:hs.audioVae+'#L389-L486',
}));
const phraseZh = {
  '(mu - per-channel mean) / per-channel std':'(mu − 每通道均值) / 每通道标准差',
  'z * per-channel std + per-channel mean':'z × 每通道标准差 + 每通道均值',
  '1x1 Conv2d QKV':'1×1 Conv2D 产生 Q/K/V',
  '1x1 Conv2d output projection':'1×1 Conv2D 输出投影',
  'Conv2d C->C/2':'Conv2D 将通道 C→C/2',
  'Conv2d stride2':'Conv2D，空间 stride=2',
  'RMS normalization':'RMS 归一化',
  'RMS_norm(images=False)':'沿通道做 RMS 归一化，使用视频张量布局',
  'T5 RMS normalization':'T5 RMS 归一化',
  'attention: QK^T + relative bias + padding mask; no 1/sqrt(d) factor in this T5 implementation':'注意力 logits 为 QKᵀ + 相对位置偏置 + padding mask；这份 T5 源码直接采用该点积分数',
  'attn.o: 4096->4096 and residual addition':'attn.o：4096→4096，再加回残差',
  'attn.q, attn.k, attn.v: 4096->4096, 64 heads x64':'attn.q/k/v：4096→4096，拆为 64 个 64 维头',
  'cached temporal causal convolution to 2*C':'读取时间缓存，因果卷积扩展到 2C 通道',
  'causal Conv3d kernel1':'1×1×1 因果 Conv3D',
  'causal Conv3d kernel3':'3×3×3 因果 Conv3D',
  'causal time Conv3d stride2 with chunk cache':'读取切块缓存，沿时间做 stride=2 的因果 Conv3D',
  'clamp(-1,1)':'将像素裁到 [−1,1]',
  'dropout disabled in eval':'eval 模式中 dropout 为恒等操作',
  'elementwise product of FFN branches':'两条 FFN 分支逐元素相乘',
  'embedding lookup':'按 token ID 查嵌入表',
  'ffn.fc1: 4096->10240':'ffn.fc1：4096→10240',
  'ffn.fc2: 10240->4096 and residual addition':'ffn.fc2：10240→4096，再加回残差',
  'ffn.gate.0: 4096->10240; ffn.gate.1: GELU':'ffn.gate.0：4096→10240；ffn.gate.1：GELU',
  "keep each sample's first seq_lens valid rows":'按各样本 seq_lens 取有效文本行',
  'keep mu':'取均值 mu',
  'nearest-exact spatial x2':'用 nearest-exact 将空间放大 2 倍',
  'norm1: T5 RMS normalization':'norm1：T5 RMS 归一化',
  'norm2: T5 RMS normalization':'norm2：T5 RMS 归一化',
  'per-block bidirectional relative position bias (32 buckets)':'读取本层双向相对位置偏置，共 32 个 bucket',
  'reshape B,C,T,H,W -> B*T,C,H,W':'把 [B,C,T,H,W] 重排为 [B×T,C,H,W]',
  'reshape back and residual addition':'恢复原张量布局，再加回残差',
  'reshape channel pairs into doubled time (initial slice special case)':'把通道对展开到时间轴，时间长度加倍；首个时间片采用专门分支',
  'residual addition':'残差相加',
  'residual.0: channel RMS normalization':'residual.0：沿通道做 RMS 归一化',
  'residual.3: channel RMS normalization':'residual.3：沿通道做 RMS 归一化',
  'residual.5: dropout (p=0 in this VAE)':'residual.5：dropout，当前 VAE 的 p=0',
  'scaled dot product attention over H*W':'在同一时间平面的 H×W 空间位置做缩放点积注意力',
  'shortcut: causal Conv3d 1x1x1':'shortcut：1×1×1 因果 Conv3D',
  'shortcut: identity':'shortcut：恒等旁路',
  'spatial pad':'补齐空间边界',
  'split channels into mu and log_var':'沿通道分成 mu 和 log_var',
  '32 channels = 2*latent channels':'32 通道由两份 16 通道后验统计量组成。',
  'Causal convolution feature caches preserve temporal context across chunks.':'因果卷积缓存把前一块的时间上下文传给下一块。',
  'DiT later pads to512 before its own text embedding.':'DiT 在自身文本映射之前将文本行补到 512。',
  'Fixed mean/std vectors appear in Wan2_1_VAE.':'均值与标准差采用 Wan2_1_VAE 中固定的每通道向量。',
  'Independent parameters per block; empirical semantic role unmeasured.':'本层参数独立；逐层语义作用留待真实干预观察。',
  'Input is the first image followed by zero pixel frames.':'条件视频由首帧照片和后续补零像素帧组成。',
  'No direct attention across different time slices in this operator.':'该注意力在每个时间平面内部读取空间位置。',
  'Temporal first-slice behavior follows the cache branch; do not assume independent uniform repetition.':'首个时间片走专门的缓存分支；后续片读取已有因果上下文。',
  'This encode() returns mu without Gaussian resampling.':'此处 encode() 返回后验均值 mu。',
  'Video input is not read by the text encoder.':'本层的输入来自文字条件支路。',
  'Vocabulary size256384; pad/valid mask retained.':'词表含 256384 项；padding 与有效行掩码同时保留。',
};
const zh = (text) => phraseZh[text] ?? text.replaceAll('causal Conv3d','因果 Conv3D').replaceAll('kernel3','核大小 3').replaceAll('->','→');
const labelZh = { downsample2d:'空间降采样',downsample3d:'时空降采样',upsample2d:'空间上采样',upsample3d:'时空上采样' };
const mapWanExecution = (items) => items.map((f) => ({
  index:f.index,label:labelZh[f.label] ?? f.label,path:f.module_path,
  kind:f.kind, channels:[f.in_channels, f.out_channels],
  input:f.in_channels === null ? '分词后的 token ID 与有效行掩码。' : `${f.in_channels} 通道的当前特征。`,
  operation:f.operators.map(zh).join(' → ') + '。',
  output:f.kind === 'slice' ? '有效文本行 [L,4096] 交给所选噪声专家的文本映射。' : f.kind === 'clamp' ? 'RGB 像素交给视频输出封装。' : f.kind === 'normalize' && f.stage === 'encoder' ? '归一化的 16 通道首帧条件，与掩码共同进入 DiT 入口。' : `${f.out_channels} 通道，继续交给下一条执行记录。`,
  note:f.details.map(zh).join(' ') + (['split','normalize','denormalize','clamp','slice'].includes(f.kind) ? ' 此条按函数内步骤定位，不对应额外可学习模块。' : ''),
  source:f.source.url,
}));
const t5Floors = mapWanExecution(wan.expanded_t5_execution);
const wanVaeEncoder = mapWanExecution(wan.expanded_vae_execution.filter((f) => f.stage === 'encoder'));
const wanVaeDecoder = mapWanExecution(wan.expanded_vae_execution.filter((f) => f.stage === 'decoder'));

// Preserve numeric shapes alongside the prose for the timeline inspector.
const videoEncoderStages = h3.visualEncoder.stages;
for (const f of videoEncoderFloors) {
  const [index, part] = f.index.split('.');
  const stage = videoEncoderStages[index];
  if (stage) {
    const before = videoEncoderStages[Number(index)-1]?.outChannels ?? 128;
    f.channels = [part === 'r0' ? before : stage.outChannels,stage.outChannels];
    if (part === 'down') f.strides = [stage.temporalStride,stage.spatialStride];
  } else f.channels = { entry:[3,128], norm:[1024,1024], out:[1024,48], quant:[48,48] }[index];
}
for (const [i, f] of audioDecoderFloors.entries()) {
  const stage = h3.audioDecoder.stages[i];
  f.channels = [stage.widthOut*2,stage.widthOut];
  f.rate = stage.rate;
}

export { hs, visionFloors, languageFloors, refinerFloors, videoEncoderFloors, videoDecoderFloors, audioEncoderFloors, audioDecoderFloors, t5Floors, wanVaeEncoder, wanVaeDecoder };
