export const example = {
  text: 8,
  audioPerChannel: 405,
  audioRate: 40,
  videoFrames: 72,
  height: 24,
  width: 42,
};

export const initialToken = { frame: 6, y: 5, x: 41 };
export const initialMode = 'cube';

const pixelSpans = [1, 4, 4, 4, 4];
const pixelFps = 24;
const tile = 4;
const stripeCount = 8;
const routeBlockSize = 64;

function spatialPosition(index, size, otherSize) {
  const ratio = size / Math.sqrt(size * otherSize);
  return 32 * ((1 - ratio) / 2 + index * ratio / size);
}

export function locateToken({ frame, y, x }, mode) {
  const { text, audioPerChannel, audioRate, videoFrames, height, width } = example;
  const fullGroups = Math.floor(frame / pixelSpans.length);
  const withinGroup = frame % pixelSpans.length;
  const pixelFrame = fullGroups * 17 + pixelSpans.slice(0, withinGroup).reduce((sum, span) => sum + span, 0);
  const time = pixelFrame / pixelFps;
  const rotaryOffset = time * audioRate;
  const sampledAudio = Math.min(Math.round(rotaryOffset), audioPerChannel - 1);
  const leftRow = text + sampledAudio;
  const rightRow = leftRow + audioPerChannel;
  const videoIndex = (frame * height + y) * width + x;
  const videoRow = text + 2 * audioPerChannel + videoIndex;
  const routeBlock = Math.floor(videoIndex / routeBlockSize);

  const stripeHeight = height / stripeCount;
  const [dt, dy, dx] = mode === 'cube' ? [tile, tile, tile] : [videoFrames, stripeHeight, width];
  const starts = [frame, y, x].map((index, axis) => {
    const span = [dt, dy, dx][axis];
    return Math.floor(index / span) * span;
  });
  const [t0, y0, x0] = starts;
  const t1 = Math.min(t0 + dt, videoFrames);
  const y1 = Math.min(y0 + dy, height);
  const x1 = Math.min(x0 + dx, width);
  const size = (t1 - t0) * (y1 - y0) * (x1 - x0);
  return {
    time, videoRow, sampledAudio, leftRow, rightRow, routeBlock,
    videoPosition: [text + rotaryOffset, spatialPosition(y, height, width), spatialPosition(x, width, height)],
    audioTime: sampledAudio / audioRate,
    audioPosition: [text + sampledAudio, spatialPosition(0, width, height), spatialPosition(width - 1, width, height)],
    t0, t1, y0, y1, x0, x1, size,
    block: mode === 'cube' ? [t0 / dt, y0 / dy, x0 / dx].join(', ') : String(y0 / dy),
  };
}

const decimal = value => Number(value.toFixed(4)).toString();

export function geometryReadout(token, mode) {
  const point = locateToken(token, mode);
  const { text, audioPerChannel, width, height } = example;
  const [t, wLeft, wRight] = point.audioPosition.map(decimal);
  const interval = (from, to) => `${from}–${to - 1}`;
  return {
    time: `${decimal(point.time)} 秒`,
    text: `行 0–${text - 1}，RoPE 坐标为 (i, 0, 0)`,
    audio: `两声道的 latent ${point.sampledAudio} 对应 ${decimal(point.audioTime)} 秒`,
    left: `左声道 · 行 ${point.leftRow} · (${t}, 0, ${wLeft})`,
    right: `右声道 · 行 ${point.rightRow} · (${t}, 0, ${wRight})`,
    video: `行 ${point.videoRow} · (${point.videoPosition.map(decimal).join(', ')})`,
    blockName: mode === 'cube' ? `时空块 (${point.block})` : `横条 ${point.block}`,
    block: `帧 ${interval(point.t0, point.t1)}，行 ${interval(point.y0, point.y1)}，列 ${interval(point.x0, point.x1)}。共 ${point.size} 个视频 token。`,
    route: String(point.routeBlock),
    variables: [
      ['--marker-x', (token.x + .5) / width * 100],
      ['--marker-y', (token.y + .5) / height * 100],
      ['--block-x', point.x0 / width * 100],
      ['--block-y', point.y0 / height * 100],
      ['--block-w', (point.x1 - point.x0) / width * 100],
      ['--block-h', (point.y1 - point.y0) / height * 100],
      ['--audio-x', (point.sampledAudio + .5) / audioPerChannel * 100],
    ].map(([variable, percent]) => `${variable}:${percent}%`).join(';'),
  };
}
