import { escape } from './atlas-figure.js';
import { steps } from './wan-information-flow.js';
import { clocks } from './h3-behavior.js';
import { inks } from './atlas-closures.js';

// These diagrams describe spaces and permissible reads. They intentionally
// contain no synthetic heatmaps, attention scores or invented activations.
export function drawSpace(tree, c) {
  const wan = tree.model === 'wan', width = tree.spec.hidden;
  const base = c.color, grey = '#516363';
  const text = (x,y,label,fill = grey,size = 12) =>
    `<text x="${x}" y="${y}" font-size="${size}" text-anchor="middle" fill="${fill}">${escape(label)}</text>`;
  const line = (d,k = base,stroke = 1.6) =>
    `<path d="${d}" stroke="${k}" stroke-width="${stroke}" stroke-linecap="round" stroke-linejoin="round" fill="none"/>`;
  const rect = (x,y,w,h,k=base,alpha=.09,r=3) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" stroke="${k}" fill="${k}" fill-opacity="${alpha}" rx="${r}"/>`;
  const dot = (x,y,r,k=base) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${k}"/>`;
  const arrow = (x,y,to,k=base) => line(`M${x} ${y}H${to}m-5-4 5 4-5 4`,k);
  let body = '';
  if (c.figure === 'unit') {
    const { dims, map, axis, step = 1 } = c.unit;
    const sizes = axis === '声道时间' ? [2, 2*step] : [step < 0 ? 6 : 3, step > 1 ? 6 : 3];
    for (const [i,x] of [15,193].entries()) {
      body += text(x+37,19,i?'输出':'输入',base);
      const gap = 66/sizes[i];
      for (let j=0;j<sizes[i];j++) body += rect(x,26+j*gap,74,gap-3,base,.12,3);
      body += text(x+37,111,dims[i]+'',base,15);
    }
    body += text(141,40,map,base,14) + arrow(94,57,187) + text(141,80,axis) + text(141,111,'每处维度');
  } else if (c.figure === 'layer') {
    const rows = wan ? ['video','video','video','video'] : ['text','reference','audio','video'];
    body += text(50,17,'X['+tree.layer+']',base,14) + text(232,17,'X['+(tree.layer+1)+']',base,14);
    body += rect(14,26,72,71,base) + rect(196,26,72,71,base);
    rows.forEach((key,i) => {
      const y = 37 + i*16, color = inks[key].color;
      body += line(`M23 ${y}h54M205 ${y}h54`, color, 5);
    });
    body += line('M86 43 H95 V25 H187 V43 H196', base) + text(141,18,'旧残差',base);
    body += arrow(87,62,103) + rect(104,43,74,38,inks.module.color) + text(141,59,'读取',inks.module.color)
      + text(141,74,'逐行更新',inks.module.color) + arrow(179,62,195);
    body += text(141,117,'行地址保持 · 两端都是 N × ' + width);
  } else if (c.figure === 'matrix') {
    const rows = wan ? ['video'] : ['text','reference','audio','video'];
    const cols = c.key === 'cross' ? ['text'] : rows;
    const titles = { text: wan ? '文字' : '图文', reference: '参考', audio:'音频',video:'视频' };
    const x = 87, y = 25, dx = 164 / cols.length, dy = 80 / rows.length;
    for (const [i,k] of rows.entries()) {
      body += text(63, y+dy*(i+.5)+4, titles[k], inks[k].color);
      for (const [j,r] of cols.entries())
        body += rect(x + j*dx+1, y + i*dy+1, dx-3, dy-3, inks[r].color, .11);
    }
    for (const [j,k] of cols.entries()) body += text(x+(j+.5)*dx,y-7,titles[k],inks[k].color);
    if (wan) body += text(169,69,c.key === 'cross' ? 'N × 512' : 'N × M',base,16);
    body += text(20,68,'查询',grey,11) + text(271,17,'键',grey,11) + text(141,122,'可读范围 · 格子不表示概率大小',grey,11);
  } else if (c.figure === 'grid') {
    for (let plane = 2; plane >= 0; plane--) {
      const x = 18+plane*15, y = 42-plane*15;
      body += `<rect x="${x}" y="${y}" width="88" height="60" fill="#fffefa"/>`;
      for (let j=0;j<3;j++) for (let i=0;i<4;i++)
        body += rect(x+22*i,y+20*j,21,19,base,plane === 0 && i<2 && j<2 ? .27 : .04,1);
    }
    const decoder = c.key === 'visualDecoder';
    body += arrow(144,55,176) + rect(185,24,86,62,base,.12,10);
    body += text(228,48,decoder ? '解码' : '局部块',base);
    body += text(228,69,decoder ? 'RGB' : wan && c.key === 'pack' ? '36 × 4' : (wan ? '16' : '24') + ' × 4', base,15);
    body += text(81,120,'时间 × 高 × 宽') + text(228,106,decoder ? '拼回画面' : '1 × 2 × 2');
  } else if (c.figure === 'sound') {
    for (let i=0;i<2;i++) {
      const y = 39+40*i;
      body += text(18,y+4,i ? '右' : '左',base,13);
      for (let j=0;j<7;j++) body += rect(38+j*31,y-9,23,18,base,.12,6);
    }
    body += line('M143 15v84', inks.video.color, 1.2) + text(143,11,'同一时间',inks.video.color,11);
    body += text(141,118,'每行 32 维 · 两路独立坐标');
  } else if (c.figure === 'steps') {
    const values = wan ? [steps.map(s => 1-s.sigma).concat(1)] :
      ['video','audio'].map(key => Array.from({length:50},(_,i)=>clocks(i)[key]));
    body += line('M22 11 V99 H264',grey,1);
    values.forEach((series,i) => {
      const ink = i ? inks.audio.color : inks.video.color;
      const path = series.map((v,j) => [22+j*242/(series.length-1),99-82*v]);
      body += line('M' + path.map(p => p.join(',')).join('L'),ink,1.8);
      for (const j of [tree.step,tree.step+1]) body += dot(...path[j],3.5,ink);
    });
    body += text(57,14,wan ? '1 − σ' : 't',base) + text(140,120,wan ? 'D4 · 标出本段两端' : '青为视频，紫为音频 · 本段两端');
  } else if (c.figure === 'modulation') {
    const rows = wan ? ['video'] : ['video','text','audio'];
    rows.forEach((key,i) => {
      const y = (wan ? 49 : 24) + i*25;
      body += text(28,y+14,inks[key].name,inks[key].color);
      for (let j=0;j<6;j++) body += rect(57+j*35,y,29,20,inks[key].color,.16);
    });
    body += text(105,15,'注意力',base) + text(210,15,'前馈',base);
    body += text(141,117,'各取平移、缩放和写回门 · 宽 ' + width);
  } else {
    const dims = c.key === 'qkv' ? [width, tree.spec.heads + ' × 128','Q · K · V']
      : c.key === 'ffn' ? [width,tree.spec.ffnWidth,width]
      : c.key === 'head' ? [width, '读出', wan ? '64' : '96 / 32']
      : c.key === 'embedding' ? [wan ? '文字' : '图文', wan ? '24 层' : '取第 50 层', wan ? '4096' : '5120']
      : [wan ? '4096' : '5120', wan ? 'GELU' : '两层精炼',width];
    for (const [j,x] of [45,141,237].entries()) {
      const h = j === 1 && c.key === 'ffn' ? 84 : 50;
      body += rect(x-36,52-h/2,72,h,base,.12,8);
      body += text(x,56,dims[j],base,13);
      if (j<2) body += arrow(x+39,52,x+57);
    }
    body += text(141,116,c.key === 'ffn' ? '逐行映射 · 行与行之间没有读取' : '从左到右 · 端口与特征宽度');
  }
  return `<svg class="af-space" viewBox="0 0 282 128" role="img" aria-label="${escape(c.title + '。' + c.geometry)}" font-family="system-ui, sans-serif">${body}</svg>`;
}
