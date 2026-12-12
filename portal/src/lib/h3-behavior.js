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
  original:['完整读取','车头和喇叭各自发出一次查询。两行都能读到车头和灯杆，各自分配权重。'],
  text:['提高文字匹配','只提高车头查询对文字的分数。它分给声音和画面的份额都缩小了，车头与灯杆的权重之比没变。'],
  prune:['裁去部分视频','只让车头查询少看灯杆所在的两个位置。剩下的候选重新分配权重，声音的份额随之上升。喇叭查询仍能读到灯杆。'],
  restore:['恢复分组总份额','保留刚才的裁剪，用完整读取的结果恢复各组份额。两条色带又一样了，视频组的份额却全给了车头，灯杆的线索仍然缺失。'],
};

// One-hot values mark text, first frame, sound, car and lamp. The last two
// coordinates are distinct contents of a single video group.
function grouped([text,frame,sound,car,lamp]) {
  return [text,frame,sound,car+lamp];
}

export function readScene(core,action) {
  if (!Object.hasOwn(alternatives,action)) throw RangeError('未知对照');
  // Each query selects a coordinate of the same keys after the 1/sqrt(d) scale.
  const keys=[
    [0,action==='text'?5:1,1], [1,1,1], [2,2,1],
    [3,1,3], [3,1,1], [4,1,1], [4,1,2],
  ];
  const read=(query,rows)=>core.executeLab('paper','online_attention',{
    q:[query], k:rows.map(([,v,a])=>[Math.log(v),Math.log(a)]), chunk:2,
    v:rows.map(([i])=>[0,1,2,3,4].map(k=>Number(k===i)))
  }).value.output[0];
  const audio=read([0,Math.SQRT2],keys);
  const videoQuery=[Math.SQRT2,0];
  const cut=action==='prune' || action==='restore';
  let video=read(videoQuery,cut?keys.filter(([i])=>i!==4):keys);
  if (action==='restore') {
    // Offline control: keep each surviving group's conditional readout u_m
    // and replace only its share p_m with the one from the full row.
    const full=grouped(read(videoQuery,keys)), kept=grouped(video);
    video=video.map((value,i)=>{
      const group=Math.min(i,3);
      return value/kept[group]*full[group];
    });
  }
  return {shares:grouped(video),video,audio};
}

export function readShares(core,action) {
  return readScene(core,action).shares;
}
