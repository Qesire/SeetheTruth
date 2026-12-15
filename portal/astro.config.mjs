import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import rehypeKatex from 'rehype-katex';
import rehypeTableScroll from './src/lib/rehype-table-scroll.js';

export default defineConfig({
  base: '/portal/dist',
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  integrations: [mdx({ remarkPlugins: [remarkGfm, remarkMath], rehypePlugins: [rehypeKatex, rehypeTableScroll] })],
});
