import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { byId } from '../../lib/catalog.js';

export function getStaticPaths() {
  const { native } = byId.get('experiment:online-attention');
  return [native.source, 'learning_experience_core.js'].map(source => ({
    params: { asset: source.slice(0, -3) },
    props: { source },
  }));
}

export function GET({ props }) {
  return new Response(readFileSync(resolve('..', props.source)), {
    headers: { 'Content-Type': 'text/javascript; charset=utf-8' },
  });
}
