import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const require = createRequire(import.meta.url);
export const catalog = require(resolve('scripts/build.cjs')).buildCatalog();

export const groups = {
  papers: '论文',
  concepts: '背景概念',
  mechanisms: '机制',
  experiments: '原生实验',
  instruments: '认知仪器',
  questions: '研究问题',
};

export const items = Object.keys(groups).flatMap(group =>
  catalog[group].map(entry => ({ ...entry, group, slug: entry.id.split(':')[1] })),
);
export const byId = new Map(items.map(item => [item.id, item]));

export function portalPath(path = '') {
  return `${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path}`;
}

export function itemPath(item) {
  return portalPath(`${item.group}/${item.slug}/`);
}

export function related(id) {
  return catalog.relations
    .filter(edge => edge.from === id || edge.to === id)
    .map(edge => ({ ...edge, item: byId.get(edge.from === id ? edge.to : edge.from) }));
}

export function experimentPath(item) {
  const paperPatches = { online_attention: 'online_attention', lora: 'lora_linear' };
  const patch = item.native.lab === 'paper' ? paperPatches[item.native.action] : undefined;
  return `/${item.href}${patch ? '?patch=' + patch : ''}`;
}
