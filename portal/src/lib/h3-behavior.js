// MiniMaxH3Scheduler.set_timesteps, default base model, no custom sigmas.
// The final grid point is an endpoint, not an extra model call.
export function clocks(point,count=50) {
  if(!Number.isInteger(count) || count<2 || !Number.isInteger(point) || point<0 || point>=count)
    throw RangeError('时间网格越界');
  const u=1-point/(count-1);
  const t=s=>1-s*u/(1+(s-1)*u);
  return {video:t(12),audio:t(3),terminal:point===count-1};
}

export const alternatives={
  original:['完整读取','同一条视频查询把一份总权重分给所有可见来源。'],
  text:['提高文字匹配','只抬高文字的分数，其他来源的份额一起缩小。视频内部各候选的权重之比保持原样。'],
  prune:['裁去部分视频','音频的连接、分数和值全部保留，它在总读出中的份额却上升了，因为分母里少了一部分视频候选。'],
};
// Unit query and one-hot values recover the per-source probability mass,
// not an estimate of sound intensity. Use the portal's native attention lab.
export function readShares(core,action) {
  if (!Object.hasOwn(alternatives,action)) throw RangeError('未知对照');
  const groups=[0,1,2,3,3,3,3];
  const mass=[action==='text'?5:1,1,2,1,1,1,1];
  if (action==='prune') {groups.splice(-2);mass.splice(-2);}
  const result=core.executeLab('paper','online_attention',{
    q:[[1]], k:mass.map(m=>[Math.log(m)]), chunk:2,
    v:groups.map(i=>[0,1,2,3].map(k=>Number(k===i)))
  });
  const output=result.value.output[0];
  const sum=mass.reduce((a,b)=>a+b);
  output.forEach((x,i)=>{
    const ref=mass.reduce((s,m,j)=>groups[j]===i?s+m:s,0)/sum;
    if(!(Math.abs(x-ref)<1e-10)) throw Error('分组权重核对失败');
  });
  return output;
}
