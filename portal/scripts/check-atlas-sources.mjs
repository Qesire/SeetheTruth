// Optional evidence audit. Reading the indicated files is sufficient.
// No model, inference runtime or downloaded code is executed.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { sourceFiles,sourceMark,sourceScope } from '../src/lib/atlas-sources.js';
import { outputPort } from '../src/lib/atlas-tensors.js';
import { executionTree } from '../src/lib/atlas-execution.js';
import { instructions,siteOf } from '../src/lib/atlas-instructions.js';

const root=process.argv[2];
if (!root) throw Error('Supply a directory containing <key>.txt or <owner>/<repo>/<path>, or pass --fetch.');
async function source(file,record) {
  const url=new URL(record.url);
  assert.equal(url.origin,'https://github.com');
  const [,owner,repo,blob,revision,...rest]=url.pathname.split('/');
  assert.equal(blob,'blob');
  if (root==='--fetch') {
    const raw=new URL([owner,repo,revision,...rest].join('/'),'https://raw.githubusercontent.com/');
    const response=await fetch(raw,{signal:AbortSignal.timeout(30000)});
    if (!response.ok) throw Error(raw+' '+response.status);
    return await response.text();
  }
  try {
    return await readFile(resolve(root,file+'.txt'),'utf8');
  } catch (err) {
    if (err.code!=='ENOENT') throw err;
    return readFile(resolve(root,owner,repo,...rest),'utf8');
  }
}
const bodies={};
for (const [file,record] of Object.entries(sourceFiles)) {
  const text=(await source(file,record)).replaceAll('\r\n','\n');
  assert.equal(createHash('sha256').update(text).digest('hex'),record.sha256,file+' differs from '+record.url);
  bodies[file]=text.replace(/\n$/,'').split('\n');
  assert.equal(bodies[file].length,record.lines,file+' line count');
}
function extract({file,a,b}) {
  return bodies[file].slice(a-1,b).join('\n');
}
const anchors=new Set();
let checks=0;
const wan=executionTree('wan'), h3=executionTree('h3');
for (const tree of [wan,h3,executionTree('wan',1,1),executionTree('wan',3,39),executionTree('h3',1,1),executionTree('h3',48,49)]) {
  for(const ref of sourceScope(tree).refs) {
    assert.ok(extract(ref).trim());
    anchors.add(ref.href);
  }
  const seen=new Set();
  for (const n of tree.leaves) {
    const site=siteOf(tree,n.id);
    if (!site||seen.has(site.key)) continue;
    seen.add(site.key);
    for (const mode of instructions(tree,n.id).options) {
      for (const step of instructions(tree,n.id,mode).nodes.values()) {
        if (step.origin) continue;
        const code=extract(step.ref).split('\n').map(s=>s.trim()).filter(s=>s&&!s.startsWith('#'));
        assert.ok(code.length,step.ref.href+' '+step.label);
        anchors.add(step.ref.href);
      }
    }
  }
}
// Match tokens in *execution* order. A nested call can legitimately return
// to an earlier line of an outer function. Do not sort source line numbers.
function order(tree,site,mode,expected) {
  const steps=[...instructions(tree,site,mode).nodes.values()].filter(n=>n.ref);
  let at=-1;
  for (const [key,pattern] of expected) {
    const mark=sourceMark(key);
    at=steps.findIndex((s,i)=>i>at&&s.ref.file===mark.file&&s.ref.a<=mark.a&&mark.b<=s.ref.b);
    assert.notEqual(at,-1,tree.model+' '+site+' '+mode+' '+key+' out of order');
    assert.match(extract(mark),pattern,key);
    checks++;
  }
}
order(wan,'q','normal',[
  ['wm:138',/norm_q\(self\.q\(x\)\)\.view/],['wm:82',/x\.float/],['wm:85',/rsqrt/],
  ['wm:138',/view/],['wm:139',/norm_k/],['wm:140',/self\.v/],['wm:51',/view_as_complex/],['wm:66',/stack/],
  ['wm:51',/view_as_complex/],['wm:66',/stack/],
]);
order(wan,'patch','normal',[
  ['wm:448',/patch_embedding/],['wm:450',/shape/],['wm:449',/grid_sizes/],['wm:451',/flatten/],
  ['wm:451',/transpose/],['wm:452',/seq_lens/],['wm:453',/assert/],['wm:455',/new_zeros/],
  ['wm:455',/cat/],['wm:454',/torch.cat/],
]);
for (const mode of ['normal','fa2']) {
  const fa2=mode==='fa2';
  order(wan,'scores',mode,[
    ['wattention:64',/flatten/],['wattention:79',/u\[:v\]/],['wattention:80',/u\[:v\]/],
    ['wattention:82',/q\.to\(v\.dtype\)/],['wattention:83',/k\.to\(v\.dtype\)/],
    [fa2?'wattention:117':'wattention:100',/cu_seqlens_q/],[fa2?'wattention:119':'wattention:102',/cu_seqlens_k/],
    [fa2?'wattention:113':'wattention:96',/flash_attn_varlen_func/],[fa2?'wattention:127':'wattention:110',/unflatten/],
    ['wattention:130',/type\(out_dtype\)/],
  ]);
}
order(wan,'vae1','later',[
  ['wv:203',/shortcut/],['wv:207',/clone/],['wv:31',/to\(x\.device\)/],['wv:32',/cat/],
  ['wv:34',/pad/],['wv:36',/forward/],['wv:216',/feat_cache\[idx\] = cache_x/],['wv:220',/x \+ h/],
]);
order(wan,'t51','normal',[
  ['wt5:240',/embedding/],['wt5:97',/self.q/],['wt5:98',/self.k/],['wt5:99',/self.v/],
  ['wt5:109',/masked_fill_/],['wt5:112',/einsum.*\+ attn_bias/],['wt5:113',/softmax/],
  ['wt5:114',/einsum/],['wt5:118',/self.o/],['wt5:137',/self.fc1\(x\) \* self.gate/],['wt5:139',/self.fc2/],
]);
order(wan,'mask','normal',[
  ['wpipe:289',/torch.ones/],['wpipe:290',/= 0/],['wpipe:292',/0:1/],['wpipe:292',/repeat_interleave/],
  ['wpipe:292',/1:/],['wpipe:291',/concat/],['wpipe:295',/view/],['wpipe:296',/transpose/],['wpipe:296',/\[0\]/],
]);
for(const name of ['decode9','decode13']) {
  order(wan,name,'normal',[['wv:105',/idx/],['wv:107',/Rep/],['wv:139',/rearrange/],['wv:141',/rearrange/]]);
  for(const [mode,call] of [['next',128],['later',130]]) order(wan,name,mode,[
    ['wv:111',/clone/],...(mode==='next'?[['wv:123',/zeros_like/]]:[['wv:116',/unsqueeze/],['wv:31',/to\(/],['wv:32',/cat/]]),
    ['wv:34',/pad/],['wv:'+call,/time_conv/],['wv:131',/cache_x/],['wv:134',/reshape/],
    ['wv:135',/stack/],['wv:137',/reshape/],['wv:139',/rearrange/],['wv:141',/rearrange/],
  ]);
}
order(wan,'nextV','normal',[['ws:81',/noise_pred/],['ws:82',/item/],['ws:83',/latents/],
  ['ws:83',/flow_pred \* sigma/],['ws:86',/item/],['ws:87',/flow_pred \* sigma_n/],['ws:89',/latents.dtype/]]);
order(h3,'q','normal',[
  ['hm:179',/to_q/],['hm:180',/to_k/],['hm:181',/to_v/],['hm:185',/query.unflatten/],['hm:186',/key.unflatten/],
  ['hm:187',/value.unflatten/],['hm:189',/norm_q/],['hm:190',/norm_k/],['hm:66',/rotary/],['hm:74',/contiguous/],['hm:66',/rotary/],
]);
order(h3,'q','fused',[['hm:177',/to_qkv.*chunk\(3/],['hm:185',/unflatten/]]);
order(h3,'clock','normal',[
  ['hloop:114-115',/row_timestep_plan/],['hloop:124',/hidden_states/],['hloop:125',/audio_hidden_states/],
  ['hloop:126',/encoder_hidden_states/],['hm:657',/position_ids/],['hm:660',/token_tags/],
  ['hm:96',/float/],['hm:101',/cos/],['hm:672',/proj_in/],['hm:673',/audio_proj_in/],['hm:674',/context_embedder/],
]);
order(h3,'vision8','normal',[
  ['qwen:192',/reshape/],['qwen:192',/permute/],['qwen:192',/unbind/],
  ['qwen:197',/transpose/],['qwen:198',/transpose/],['qwen:199',/transpose/],
  ['qwen:225',/cu_seqlens/],['qwen:227',/tolist/],['qwen:244',/cat/],
  ['qwen:246',/reshape/],['qwen:247',/proj/],['qwen:274',/mlp/],['qwen:104',/norm/],['qwen:749',/append/],
]);
order(h3,'lang0','normal',[
  ['qwen:428',/q_proj/],['qwen:428',/view/],['qwen:428',/q_norm/],['qwen:428',/transpose/],
  ['qwen:429',/k_proj/],['qwen:430',/v_proj/],['qwen:380',/q_embed/],['qwen:381',/k_embed/],
  ['qwen:435',/past_key_values/],['qwen:444',/attention_interface/],['qwen:455',/contiguous/],['qwen:456',/o_proj/],
]);
order(h3,'visionPatch','normal',[
  ['qwen:1060',/\.type/],['qwen:72',/\.view/],['qwen:75',/\.to/],['qwen:75',/proj/],['qwen:75',/\.view/],
  ['qwen:649',/linspace/],['qwen:650',/linspace/],['qwen:652',/floor/],['qwen:657',/dh/],
  ['qwen:663',/indices/],['qwen:670',/weights/],['qwen:678',/tolist/],['qwen:679',/tolist/],
  ['qwen:681',/tensor/],['qwen:682',/tensor/],['qwen:685',/pos_embed/],['qwen:685',/weight_tensor/],
  ['qwen:686',/pos_embeds/],['qwen:688',/split/],['qwen:693',/repeat/],['qwen:695',/view/],
  ['qwen:696',/permute/],['qwen:697',/flatten/],['qwen:700',/cat/],['qwen:717',/pos_embeds/],
]);
order(h3,'visionMap','normal',[
  ['qwen:606',/item/],['qwen:88',/arange/],['qwen:89',/outer/],['qwen:610',/item/],['qwen:611',/empty/],
  ['qwen:623',/row_idx/],['qwen:624',/col_idx/],['qwen:626',/expand/],['qwen:627',/expand/],
  ['qwen:629',/stack/],['qwen:635',/pos_ids/],['qwen:638',/freq_table/],['qwen:639',/flatten/],
  ['qwen:721',/size/],['qwen:722',/reshape/],['qwen:723',/reshape/],['qwen:724',/cat/],
  ['qwen:725',/cos/],['qwen:725',/sin/],['qwen:727',/grid_thw/],['qwen:727',/repeat_interleave/],
  ['qwen:727',/cumsum/],['qwen:735',/pad/],
]);
order(h3,'merge','normal',[
  ['qwen:104',/norm/],['qwen:104',/view/],['qwen:105',/linear_fc1/],['qwen:105',/act_fn/],['qwen:105',/linear_fc2/],
]);
order(h3,'tokens','normal',[
  ['qwen:1062',/prod/],['qwen:1062',/spatial_merge_size/],['qwen:1062',/tolist/],['qwen:1063',/split/],
  ['qwen:1139',/cat/],['qwen:1139',/\.to/],['qwen:1087',/image_token_id/],['qwen:1088',/video_token_id/],
  ['qwen:1090',/sum/],['qwen:1091',/expand_as/],['qwen:1091',/\.to/],['qwen:1092',/special_image_mask/],
  ['qwen:1092',/numel/],['qwen:1097',/sum/],['qwen:1098',/expand_as/],['qwen:1098',/\.to/],
  ['qwen:1143',/masked_scatter/],['qwen:1169',/image_mask/],
]);
order(h3,'languageMap','normal',[
  ['qwen:939',/ones/],['qwen:947',/\.to/],['qwen:949',/attention_mask/],['qwen:951',/argwhere/],
  ['qwen:955',/tolist/],['qwen:969',/t, h, w/],['qwen:989',/item/],['qwen:995',/expand/],
  ['qwen:998',/arange/],['qwen:999',/arange/],['qwen:1000',/arange/],['qwen:1001',/stack/],
  ['qwen:1002',/st =/],['qwen:1007',/expand/],['qwen:1009',/cat/],['qwen:1010',/\.to/],['qwen:1010',/attention_mask/],
  ['qwen:1011',/max/],['qwen:1012',/tensor/],['qwen:1207',/rope_deltas/],['qwen:818',/arange/],
  ['qwen:832',/text_position_ids/],['qwen:834',/create_causal_mask/],['qwen:323',/expand/],['qwen:324',/float/],
  ['qwen:328',/@/],['qwen:328',/transpose/],['qwen:309',/freqs_t/],['qwen:313',/idx/],['qwen:313',/idx/],
  ['qwen:330',/cat/],['qwen:331',/cos/],['qwen:332',/sin/],['qwen:334',/cos.to/],['qwen:334',/sin.to/],
]);
order(h3,'tap0','normal',[['qwen:879',/to\(/],['qwen:880',/to\(/],['qwen:881',/visual_pos_masks/],['qwen:881',/clone/],['qwen:882',/hidden_states/]]);
order(h3,'vae4','normal',[
  ['hv:119',/residual/],['hv:120',/norm1/],['hv:65',/F\.conv3d/],['hv:122',/norm2/],
  ['hv:65',/F\.conv3d/],['hv:125',/conv_shortcut/],['hv:126',/residual \+/],
]);
order(h3,'decoder0','normal',[
  ['hv:309',/to_q/],['hv:310',/to_k/],['hv:311',/to_v/],['hv:314',/norm_q/],['hv:315',/norm_k/],
  ['hv:319',/cos/],['hv:322',/query_pass/],['hv:323',/key_pass/],['hv:324',/chunk/],['hv:325',/chunk/],
  ['hv:326',/cat/],['hv:327',/cat/],['hv:328',/cat/],['hv:329',/cat/],['hv:331',/dispatch/],['hv:339',/flatten/],['hv:340',/to_out/],
]);
order(h3,'final','normal',[
  ['hm:153',/shift, scale = self.linear/],['hm:155',/self.norm/],['hm:156',/scale.index_select/],
  ['hm:702',/norm_out/],['hm:703',/proj_out/],['hm:703',/index_select/],['hm:704',/audio_proj_out/],['hm:704',/index_select/],
]);
order(h3,'amp0','normal',[
  ['h3audio:477',/ups/],...Array.from({length:3},()=>[
    ['h3audio:480',/resblocks/],['h3audio:217',/upsample/],['h3audio:218',/self.act/],['h3audio:219',/downsample/],
    ['h3audio:420',/conv1/],['h3audio:421',/conv2/],['h3audio:422',/residual \+/],['h3audio:481',/residual \+ block/],
  ]).flat(),['h3audio:482',/residual \/ self.num_kernels/],
]);
order(h3,'nextV','normal',[
  ['hloop:230',/noise_pred/],['hloop:232',/latents/],['hs:322',/denoised/],['hs:328',/ratio/],
  ['hs:329',/prev_sample/],['hs:332',/_step_index/],['hloop:229',/latents/],
]);
for (const [tree,file,slots] of [
  [wan,'wattention',[['qPacked',64,'q.flatten'],['kPacked',79,'zip(k, k_lens)'],['vPacked',80,'zip(v, k_lens)'],['scores',96,'flash_attn_varlen_func']]],
  [wan,'wm',[['freqs',442,'freqs.to'],['concat',445,'cat'],['patchConv',448,'patch_embedding'],['position',449,'grid_sizes'],
    ['patchRows',451,'flatten'],['validLength',452,'seq_lens'],['patch',454,'torch.cat'],
    ['time',465,'time_embedding'],['mod',468,'time_projection'],['text',473,'text_embedding'],['residual',490,'block(']]],
  [h3,'hm',[['poswave',666,'rope('],['video',672,'proj_in'],['audio',673,'audio_proj_in'],
    ['embed',674,'context_embedder'],['refine0',675,'token_refiner'],['patch',677,'new_zeros'],['time',685,'time_proj'],
    ['adaIndex',689,'adaln_indices'],['residual',697,'block(']]],
  [h3,'hpipeline',[['layout',383,'PrepareLayout'],['refNoise',384,'PrepareConditionLatents'],
    ['vnoise',385,'PrepareLatents'],['noise',386,'FL2VAPrepareLatents'],['grid',387,'SetTimesteps']]],
  [h3,'hdec',[['unpack',107,'latents'],['mono',124,'audio_latents'],['videoIn',190,'vae.decode'],
    ['rgb',194,'postprocess_video'],['audioIn',251,'audio_vae.decode'],['stereo',252,'permute'],
    ['sampleRate',253,'sampling_rate'],['delivery',256,'return components, state']]],
]) {
  let t=-Infinity;
  for (const [id,line,token] of slots) {
    assert.ok(bodies[file][line-1].includes(token),file+':'+line);
    const n=tree.records.get(id);
    const next=tree.clock.tickAt(n.first)+n.offset;
    assert.ok(next>t,id+' out of order');
    t=next;
    checks++;
  }
}
assert.match(extract(sourceMark('wm:145-151')),/k_lens=seq_lens/);
assert.doesNotMatch(extract(sourceMark('wm:145-151')),/q_lens=/);
assert.match(extract(sourceMark('hpipeline:638')),/VideoDecodeStep, MiniMaxH3AudioDecodeStep/);
assert.match(extract(sourceMark('hpipeline:746-752')),/TextEncoderStep[^]*VaeEncoderStep[^]*DenoiseStep[^]*DecodeStep/);
const config=JSON.parse(bodies.hconfig.join('\n'));
assert.equal(h3.spec.layers,config.num_layers);
assert.equal(h3.spec.hidden,config.hidden_size);
assert.equal(h3.spec.heads,config.num_attention_heads);
assert.equal(h3.spec.ffnWidth,config.ffn_hidden_size);
assert.equal(config.adaln_out_features,config.hidden_size*3*6);
assert.equal(config.patch_size.reduce((n,d)=>n*d,config.latents_dim),96);
const tower=name=>h3.leaves.filter(n=>n.unit?.stack===name);
function widths(id,labels) {
  const steps=instructions(h3,id).nodes;
  for(const [label,width] of Object.entries(labels)) {
    const n=[...steps.values()].find(n=>n.label===label);
    assert.equal(n?.spec?.width,width,id+' / '+label);
  }
}
const {text_config:text,vision_config:vision}=JSON.parse(bodies.hqconfig.join('\n'));
assert.equal(tower('language').length,text.num_hidden_layers);
assert.equal(tower('vision').length,vision.depth);
assert.equal(outputPort(h3,'lang0').width,text.hidden_size);
assert.equal(outputPort(h3,'vision0').width,vision.hidden_size);
assert.equal(vision.out_hidden_size,text.hidden_size);
assert.equal(vision.num_position_embeddings,48**2);
assert.deepEqual(text.rope_scaling.mrope_section,[24,20,20]);
assert.equal(text.rope_scaling.mrope_section.reduce((a,b)=>a+b)*2,text.head_dim);
const pixels=vision.in_channels*vision.temporal_patch_size*vision.patch_size**2;
const vh=vision.hidden_size/vision.num_heads;
widths('qwenInputs',{'发送并转换图块':pixels});
widths('visionPatch',{'对齐视觉塔类型':pixels,'查四角位置嵌入':vision.hidden_size});
widths('visionMap',{'位置与频率外积':vh/4,'合并空间轴':vh/2,'余弦表':vh,'正弦表':vh});
widths('merge',{'逐行投影':vision.hidden_size*vision.spatial_merge_size**2,'投影至图文宽度':text.hidden_size});
widths('languageMap',{'交错写入宽度角':text.head_dim/2,'自拼接到头宽':text.head_dim});
assert.deepEqual(vision.deepstack_visual_indexes.map(i=>'vision'+i),[0,1,2].map(i=>h3.records.get('tap'+i).reads[1]));
widths('lang0',{'Q 线性投影':text.num_attention_heads*text.head_dim,'K 线性投影':text.num_key_value_heads*text.head_dim,
  'V 线性投影':text.num_key_value_heads*text.head_dim,'门投影':text.intermediate_size});
widths('vision8',{'视觉联合投影':vision.hidden_size*3,'扩展视觉特征':vision.intermediate_size,
  '合并后 LayerNorm':vision.hidden_size*vision.spatial_merge_size**2,'投影到语言宽度':vision.out_hidden_size});
const video=JSON.parse(bodies.hvconfig.join('\n')), vit=video.vit_decoder_kwargs;
assert.equal(tower('decoder').length,vit.num_layers);
assert.equal(outputPort(h3,'decoder0').width,vit.heads*vit.dim_head);
assert.equal(outputPort(h3,'videoAngles').width,vit.rope_dim_ratio*vit.dim_head);
assert.equal(outputPort(h3,'vae19').width,video.z_channels);
assert.deepEqual(tower('vae').filter(n=>n.unit.row.strides).map(n=>n.unit.row.strides),
  video.space_down.map((s,i)=>[video.time_down[i],s]).filter(([t,s])=>t!==1||s!==1));
const audio=JSON.parse(bodies.haconfig.join('\n')).metadata.kwargs;
assert.equal(outputPort(h3,'mono').width,audio.vae_latent_channels);
assert.equal(outputPort(h3,'audioIn').width,audio.decoder_dim);
assert.deepEqual(tower('amp').map(n=>n.unit.row.rate),audio.decoder_rates);
assert.equal(audio.sample_rate/audio.decoder_rates.reduce((a,b)=>a*b),40);
for (const [attr,key] of [['num_heads','heads'],['num_layers','layers'],['dim','hidden'],['ffn_dim','ffnWidth']]) {
  const entry=bodies.wconfig.find(line=>line.startsWith('i2v_A14B.'+attr+' = '));
  assert.equal(Number(entry.split(' = ')[1]),wan.spec[key]);
}
assert.match(extract(sourceMark('wconfig:35')),/sample_steps = 40/);
assert.equal(wan.spec.calls,4);
console.log(JSON.stringify({files:Object.keys(bodies).length,anchors:anchors.size,orderChecks:checks}));
