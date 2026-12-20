// Pinned source anchors. Digests use UTF-8 with LF line endings. The
// optional audit script checks a local checkout without publishing sources.
export const sourceFiles = {
  hqconfig: { url:'https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json', lines:62, sha256:'d2dd0c60d01b9e195d9447c52da61c7302d28828524914c044d9c6e1b81d0427' },
  hvconfig: { url:'https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/source/config.json', lines:71, sha256:'66c68f541e6578ce613ce7a0fc985eb59097038829e49f7535e6d08e6d95ab12' },
  haconfig: { url:'https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/metadata.json', lines:29, sha256:'755d0529d43b2b5c83590f6f44ca659bc68e6a21b01d5669c93e8b2965749bff' },
  wconfig: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py', lines:37, sha256:'1cddca2dd2976df3d08c602e437a8d1aec94b33b3cb4dea3187003dbe5195cd2' },
  wm: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py', lines:546, sha256:'8b39115298ca7322806c19b3165b3f435a94fe4a58f0624aec24f8e7f4997432' },
  hm: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py', lines:708, sha256:'f9758cc36131bb7425655f4ce6106d1ebd2f75de02877c6748883a56c5afc47b' },
  hconfig: { url:'https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json', lines:27, sha256:'f619093a231fcfbcc3d035bec26c50ad864e7331a500d5c519f5045dc1e50458' },
  wv: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/vae2_1.py', lines:663, sha256:'d0dfe9eccd0cdbcb37ffde9887579be58f4c1bb6fc2dbb1b72e8916e170df180' },
  hv: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py', lines:934, sha256:'58e0ed47fdee8227d738eec5bb1e7a47acc21c65ee3de01aa3795c97d679d015' },
  hen: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py', lines:770, sha256:'594345d3619198c15fadf42b0fc8c13cec324e546ba10ee4c60c3d06c4b8e2fb' },
  hdec: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py', lines:256, sha256:'17580a0335d870cf98870050186ac9ef8551a5da9f7c09b8fe8e21aed3853784' },
  hloop: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py', lines:293, sha256:'4c2bc8b9856c38ba1692b02e35aa68ec92beda4db273e2e71f0ebbf997e19c79' },
  hinit: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py', lines:1276, sha256:'092cb7e544a3df1e3a6d1227bf4c441c5fabecbaa21d8926dc261c358eb71040' },
  ws: { url:'https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py', lines:89, sha256:'2d560449e0559aea44d80afb539f9e97bd544e5e26abcc06236e61918d01e1db' },
  hs: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py', lines:336, sha256:'1b3dc1f0f43e3b11ee71bf540201b3fd8e3c4dfab33b19335200c362b48a139a' },
  wattention: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/attention.py', lines:179, sha256:'23fe7c6f6e4065242d95e5e188cb2d1a16bd283f05dca7e7e878977158fcfdbc' },
  wpipe: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py', lines:431, sha256:'53f4f302f7e9bc7bca2465abd3f7ff5f0e8fa909c7dc36bd0c49abb7918d5f68' },
  wt5: { url:'https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/t5.py', lines:513, sha256:'8b0cebf3192c542f92a344255a06c203df3ba24160715899a055cc8de0cd930f' },
  h3audio: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py', lines:679, sha256:'b56c5bb95a7dc99ace03df192544615c89ec01ac3b134a7f1dd7348b03731d57' },
  hpipeline: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/modular_blocks_minimax_h3.py', lines:790, sha256:'11d238ccf2625c87a578e94a7bc6456504bb6fd858a093b69931001c396dc113' },
  swiglu: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/activations.py', lines:178, sha256:'3fc5f6ad6b1e8055d7f81a5d8bda9da38bff98449b57b994183240065435386e' },
  hresize: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_encoder.py', lines:522, sha256:'5d58f97db021f9c68eda00ed148bf3d9d3ee961f9608cb061577fdceabbb886b' },
  qwen: { url:'https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py', lines:1561, sha256:'dd63ed3b124232735b3dca1bfa28f9d6b0d3f7182afcb75dde8f3e724b2b22da' },
  hembed: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/embeddings.py', lines:2386, sha256:'512e9bb699552661ba5323b7a84f1d52a6f3ee0d1390bb35d69caeacd8caf903' },
  ffimpl: { url:'https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/attention.py', lines:1748, sha256:'1bf8cb1d0295ce30a2bf8165f27a9bd399880bf46c14334069954f12bd00bafd' },
};
export function sourceMark(key) {
  const [, file, first, end] = /^(\w+):(\d+)(?:-(\d+))?$/.exec(key)||[];
  const src=sourceFiles[file], a=Number(first), b=Number(end||first);
  if (!src || a<1 || b<a || b>src.lines) throw Error('无效源码行 '+key);
  return { file, a, b, name:src.url.split('/').at(-1), href:src.url+'#L'+a+(a===b?'':'-L'+b) };
}

// The lecture composes a request from several published implementations.
// Say which path is actually represented before linking an alternate entry.
export function sourceScope(tree) {
  const wan=tree.model==='wan';
  const refs=wan?[
    ['模型宽度与层数','wconfig:17-29'],['官方采样默认值','wconfig:34-37'],
    ['官方双预测分支','wpipe:382-410'],['蒸馏调度更新','ws:80-89'],
  ]:[
    ['主干配置','hconfig:1-27'],['图文两栈','hqconfig:7-59'],
    ['视频编解码器','hvconfig:1-69'],['声道与采样率','haconfig:3-27'],
    ['调度网格','hs:168-203'],['解码次序','hpipeline:638'],
  ];
  return {
    name:wan?'D4 · 4 次预测 · 关闭 CFG':'FL2VA · 50 个网格点 · 49 次预测',
    description:wan?'按讲义交替使用两位专家，每位连续两步。输入输出和主干对照 Wan2.2，更新对照 LightX2V 蒸馏调度器。官方 I2V 默认 40 步，每步另算负向预测并做 CFG，这两项不在 D4 轨迹内。':
      '按基础 FL2VA 的关键帧条件和双调度器展开。每步先更新视频再更新音频。图文编码取第 50 份块输出，解码时先恢复两种布局，再依次解码画面和双声道。',
    refs:refs.map(([label,key])=>({label,...sourceMark(key)})),
  };
}
