// Build time only. Keep the pinned files byte-for-byte intact, including line
// breaks. Page addresses and the graph concordance refer to those line numbers.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import { toHtml } from 'hast-util-to-html';
import { toString } from 'mdast-util-to-string';
import katex from 'katex';
import GithubSlugger from 'github-slugger';
import { indexLessons } from './atlas-lessons.js';
import { earlyNotation } from './atlas-manuscript.js';
import { readingBlocks } from './atlas-reading-blocks.js';
import { displayTex } from './atlas-typesetting.js';
import { essays } from './atlas-math.js';
import { lectureCommit } from './atlas-lectures.js';

function math(state, node) {
  const displayMode = node.type === 'math';
  let value;
  try {
    const tex = node.typeset || node.value;
    value = katex.renderToString(tex, {
      displayMode, output: 'htmlAndMathml', throwOnError: true, trust: false, strict: 'ignore',
    });
    if (tex !== node.value) {
      const original=toHtml({type:'text',value:node.value});
      value=value.replace(/(<annotation encoding="application\/x-tex">)[\s\S]*?(<\/annotation>)/,
        (_,a,b)=>a+original+b);
    }
  } catch (error) {
    throw Error('L' + node.position.start.line + ' ' + error.message);
  }
  // Only KaTeX markup is raw. Source HTML is never passed through.
  const el = { type:'element', tagName:displayMode ? 'div' : 'span',
    properties:{className:[displayMode ? 'ar-equation' : 'ar-inline']}, children:[{type:'raw',value}] };
  if(node.continued) el.properties.className.push('ar-continuation');
  state.patch(node, el);
  return el;
}

const md = unified().use(remarkParse).use(remarkGfm,{singleTilde:false}).use(remarkMath)
  .use(remarkRehype,{ handlers:{math,inlineMath:math} });

function normalized(markdown) {
  // Some chapters use MathJax delimiters. Preserve the line count and keep
  // every previously folded proof in the natural reading order.
  return markdown.replace(/\r/g,'').replace(/^<\/?details(?: class="course")?>[ \t]*$/gm,'')
    .replace(/^<summary>(.+)<\/summary>$/gm,'#### $1')
    .replace(/^ *\\(?:\[|\]) *$/gm,()=>'$$')
    .replace(/\\\((.*?)\\\)/g,(_,tex)=>'$'+tex+'$');
}

function each(node, fn) {
  fn(node);
  if (node.children) for (const child of node.children) each(child,fn);
}

export function volumes(tree) {
  const records = tree.trees.flatMap(t=>t.stages.flatMap(s=>s.nodes)).concat(tree.band.shared);
  const books = indexLessons(tree);
  if (tree.source.commit !== lectureCommit) throw Error('Update lecture line references before publishing');
  return records.map(record=>({...books[record.id],blob:record.source.blob})).concat(
    essays.map(({slug,id,name,prompt})=>({id:slug, title:name+' · '+prompt, model:'shared', essay:id})));
}

export function compileVolume(book, books, root = process.cwd()) {
  const {id,href,blob} = book;
  const data = readFileSync(resolve(root,book.essay ? 'src/notes/'+id+'.mdx' : 'sources/atlas/'+id+'.md'));
  if (!book.essay && createHash('sha1').update('blob ' + data.length + '\0').update(data).digest('hex') !== blob)
    throw Error('Lecture bytes do not match the pinned tree for ' + id);
  const markdown = earlyNotation(id,normalized(data.toString()));
  const syntax = md.parse(markdown);
  readingBlocks(md,syntax,markdown,id);
  const references = new Map(books.map(b=>[b.href,b.id]));
  const headings = [], steps = [], fragments = new GithubSlugger();
  let inline = 0, display = 0;
  each(syntax,node=>{
    if (node.type==='math') {
      display++;
      node.typeset=displayTex(id,node.position.start.line,node.value);
    }
    if (node.type==='inlineMath') inline++;
    if (node.type==='heading') {
      const title=toString(node);
      headings.push({line:node.position.start.line, depth:node.depth, title, slug:fragments.slug(title)});
    }
    if (node.type==='html' && !node.value.startsWith('<!--')) throw Error('Unexpected HTML in '+id+' at '+node.position.start.line);
  });
  const html = md.runSync(syntax);
  each(html, node=>{
    if(node.tagName!=='a') return;
    const url = new URL(node.properties.href,href || 'https://github.com/Qesire/SeetheTruth/');
    if(!['https:','http:'].includes(url.protocol)) throw Error('Unsupported link in '+id);
    const local = references.get(url.href.split('#')[0]);
    node.properties={href:url.href,rel:'noopener noreferrer',target:'_blank'};
    if(local) node.properties['data-volume-link']=local;
  });
  const mark = node=>{
    const line=node.position?.start.line;
    if(!line || steps.at(-1)?.line===line) return;
    steps.push({line,end:node.position.end.line});
    node.properties['data-paragraph']=line;
  };
  const body = [];
  for (const node of html.children) {
    if(node.type!=='element') continue;
    let tag=node.tagName;
    if(tag==='table') {
      each(node,c=>{if(c.tagName==='tr') mark(c);});
    } else if(tag==='ul' || tag==='ol') {
      each(node,c=>{if(c.tagName==='li') mark(c);});
    } else mark(node);
    const rendered=toHtml(node,{allowDangerousHtml:true});
    body.push(tag==='table'?'<div class="ar-table">'+rendered+'</div>':rendered);
  }
  if (!body.length || !steps.length || steps.some((s,i)=>i && steps[i-1].line>=s.line)) throw Error('Invalid anchors for '+id);
  return { id, title:book.title, model:book.model, blob, href, headings, steps, inline, display, html:body.join('\n') };
}
