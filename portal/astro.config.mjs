import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  base: '/portal/dist',
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  integrations: [mdx({ remarkPlugins: [remarkGfm, remarkMath], rehypePlugins: [rehypeKatex] })],
});
