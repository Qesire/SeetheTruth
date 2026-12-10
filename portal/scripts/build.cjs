/* Build the research portal catalog and a browsable static P0 directory. */
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const root = path.resolve(__dirname, "../..");
const load = file => require(path.join(root, file));
const seed = JSON.parse(fs.readFileSync(path.join(root, "portal/knowledge/seed.json"), "utf8"));
const navigation = require("../knowledge/navigation.json");
const Core = load("learning_experience_core.js");
const Operators = load("operator_contracts.js");
const Knowledge = load("block_knowledge.js");
const Curriculum = load("teaching_curriculum.js");

const names = {paper:"论文",concept:"背景概念",mechanism:"机制",experiment:"原生实验",instrument:"认知仪器",question:"研究问题"};
const groups = {paper:"papers",concept:"concepts",mechanism:"mechanisms",experiment:"experiments",instrument:"instruments",question:"questions"};
const edgeTypes = new Set(["requires","implements","extends","contrasts_with","shares_structure","demonstrated_by","motivates","supports","contradicts"]);
const required = (v, message) => assert.ok(typeof v === "string" && v.trim().length, message);
const array = (v, message) => assert.ok(Array.isArray(v) && v.length, message);
const url = v => { const u = new URL(v); assert.equal(u.protocol, "https:", "Use HTTPS source and instrument links"); return u.href; };
const asset = file => {
  assert.match(file,/^[a-zA-Z0-9_.-]+$/, "Use a repository root asset");
  assert.ok(fs.statSync(path.join(root,file)).isFile(), "Resolve asset: "+file);
  return file;
};
function buildCatalog() {
  assert.equal(seed.schema,"seethetruth-portal-knowledge-v1");
  array(seed.nodes,"Provide knowledge objects"); array(seed.relations,"Provide knowledge relations");
  const ids = new Map();
  const labs = Core.labs.map(lab => ({...lab, actions:Core.describeActions(lab.id)}));
  const labIndex = new Map(labs.map(lab=>[lab.id,lab]));
  for (const lab of labs) { asset(lab.href); asset(lab.engine); }
  const inventory = Operators.inventory();
  const operators = Object.values(inventory.operators).map(op=>{
    const card = Knowledge.get(op.kind);
    assert.ok(card,"Resolve knowledge card: "+op.kind);
    return {...op, knowledge:card};
  });
  assert.equal(operators.length,inventory.count,"Project every registered operator");
  const courses = Curriculum.lessons.map(course=>{asset(course.href);return course;});
  for(const n of seed.nodes) {
    assert.ok(Object.hasOwn(names,n.type),"Use registered knowledge type");
    assert.match(n.id,/^[a-z]+:[a-z0-9]+(?:-[a-z0-9]+)*$/);
    assert.equal(n.id.split(":")[0],n.type);
    assert.equal(ids.has(n.id),false,"Use unique ID: "+n.id);
    required(n.title,n.id+" title");required(n.summary,n.id+" summary");
    array(n.tracks,n.id+" tracks");
    for(const track of n.tracks) assert.ok(Object.hasOwn(seed.tracks,track),"Resolve track "+track);
    ids.set(n.id,n);
    if (["paper","concept","mechanism"].includes(n.type)) {
      array(n.sources,n.id+" sources"); n.sources.forEach(url);
    }
    if(n.type==="paper") {
      assert.ok(["seed","drafted","reviewed","published"].includes(n.stage));
      assert.ok(["L1","L2","L3"].includes(n.targetLevel));
      for(const key of ["question","method","evidence","focus"])required(n.note[key],n.id+" "+key);
      if (n.stage !== "seed" || Object.hasOwn(n, "outline")) {
        for (const field of ["idea", "principle", "basis"]) {
          required(n.outline?.[field], n.id+" opening outline "+field);
        }
      }
    }
    if(n.type==="concept") {
      for(const key of ["definition","focus"])required(n[key],n.id+" "+key);
      for (const field of ["principle", "analogy"]) {
        if (Object.hasOwn(n, field)) required(n[field],n.id+" "+field);
      }
    }
    if(n.type==="mechanism")for(const key of ["property","transformation"])required(n[key],n.id+" "+key);
    if(n.type==="instrument") {
      assert.equal(n.launch.kind,"external-link");url(n.launch.url);array(n.tasks,n.id+" tasks");
      n.tasks.forEach(task=>required(task,n.id+" task"));
    }
    if(n.type==="question")for(const key of ["status","prediction","test"])required(n[key],n.id+" "+key);
    if(n.type==="experiment") {
      const lab=labIndex.get(n.native.lab);
      assert.ok(lab,"Resolve native lab: "+n.id);
      assert.equal(lab.engine,n.native.source,"Bind native source: "+n.id);
      assert.ok(lab.actions.some(a=>a.name===n.native.action),"Resolve action: "+n.id);
      assert.equal(lab.evidence,n.evidence,"Preserve declared evidence: "+n.id);
      required(n.task,n.id+" task");
    }
  }
  const courseIds = new Set(courses.map(course => course.id));
  const trackCoverage = { courses: new Set(), labs: new Set() };
  for (const [id, track] of Object.entries(navigation.tracks)) {
    required(track.title, id + " title");
    required(track.prompt, id + " prompt");
    for (const item of track.items) assert.ok(ids.has(item), "Resolve track item " + item);
    for (const course of track.courses) {
      assert.ok(courseIds.has(course), "Resolve track course " + course);
      trackCoverage.courses.add(course);
    }
    for (const lab of track.labs) {
      assert.ok(labIndex.has(lab), "Resolve track lab " + lab);
      required(navigation.labTitles[lab], lab + " display title");
      trackCoverage.labs.add(lab);
    }
  }
  assert.deepEqual(trackCoverage.courses, courseIds, "Cover every canonical course");
  assert.deepEqual(trackCoverage.labs, new Set(labIndex.keys()), "Cover every specialist lab");
  for (const [id, primitive] of Object.entries(navigation.primitives)) {
    required(primitive.title, id + " title");
    required(primitive.prompt, id + " prompt");
    for (const [ref, view] of Object.entries(primitive.views)) {
      assert.ok(ids.has(ref), "Resolve primitive reference " + ref);
      required(view, "Explain perspective: " + ref);
    }
  }
  for(const edge of seed.relations) {
    assert.ok(ids.has(edge.from)&&ids.has(edge.to),"Resolve relationship endpoints");
    assert.ok(edgeTypes.has(edge.type),"Use registered relation type");
    required(edge.reason,"Provide relation rationale");
    assert.ok(["conceptual","hypothesis"].includes(edge.scope));
    assert.ok(Array.isArray(edge.sources));
    if(edge.scope==="conceptual")array(edge.sources,"Anchor conceptual relationship");
    for(const s of edge.sources) s.startsWith("https://")?url(s):asset(s);
  }
  const projected = Object.fromEntries(Object.entries(groups).map(([type,key])=>[key,seed.nodes.filter(n=>n.type===type).map(n=>{
    if(n.type==="experiment") return {...n,href:labIndex.get(n.native.lab).href,action:labIndex.get(n.native.lab).actions.find(a=>a.name===n.native.action)};
    return n;
  })]));
  return {schema:"seethetruth-portal-catalog-v1",tracks:seed.tracks,...projected,relations:seed.relations,operators,courses,labs,navigation};
}

const esc = s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const link = (label,href)=>'<a href="'+esc(href)+'">'+esc(label)+'</a>';
const list = xs=>'<ul>'+xs.map(x=>'<li>'+x+'</li>').join("")+'</ul>';
const field = (k,v)=>v?'<p><strong>'+esc(k)+'：</strong>'+esc(v)+'</p>':"";
function render(catalog) {
  const nodes=Object.values(groups).flatMap(k=>catalog[k]);
  const index=new Map(nodes.map(n=>[n.id,n]));
  const anchor=id=>link(index.get(id).title,"#"+id);
  const external=u=>link(u,url(u));
  const card=n=>{
    const edges=catalog.relations.filter(e=>e.from===n.id||e.to===n.id);
    const sourceLinks=n.sources?'<p class="muted">来源</p>'+list(n.sources.map(external)):"";
    let detail="";
    if(n.type==="paper")detail=field("数学理念",n.outline?.idea)+field("设计原则",n.outline?.principle)+field("成立依据",n.outline?.basis)+field("目标深度",n.targetLevel)+field("状态",n.stage)+field("问题",n.note.question)+field("方法",n.note.method)+field("证据",n.note.evidence)+field("阅读重点",n.note.focus);
    if(n.type==="concept")detail=field("核心原理",n.principle)+field("类比",n.analogy)+field("定义",n.definition)+field("理解重点",n.focus);
    if(n.type==="mechanism")detail=field("利用性质",n.property)+field("计算变换",n.transformation);
    if(n.type==="experiment")detail=field("原生动作",n.native.lab+"/"+n.native.action)+field("认知任务",n.task)+field("声明证据",n.evidence)+'<p>'+link("打开原生实验室","../../"+n.href)+"</p>";
    if(n.type==="instrument")detail=list(n.tasks.map(esc))+'<p>'+link("项目与使用入口",n.launch.url)+"</p>";
    if(n.type==="question")detail=field("状态",n.status)+field("预测",n.prediction)+field("验证",n.test);
    const relationLinks=edges.length?'<details><summary>知识关联（'+edges.length+'）</summary>'+list(edges.map(e=>anchor(e.from)+" → "+esc(e.type)+" → "+anchor(e.to)+" · "+esc(e.reason)+" ["+esc(e.scope)+"]"))+"</details>":"";
    return '<article id="'+esc(n.id)+'"><p class="muted">'+esc(names[n.type])+'</p><h3>'+esc(n.title)+'</h3><p>'+esc(n.summary)+'</p>'+detail+sourceLinks+relationLinks+"</article>";
  };
  const nav=Object.entries(groups).map(([type,key])=>link(names[type]+" "+catalog[key].length,"#"+key)).join(" · ");
  const tracks=Object.entries(catalog.tracks).map(([id,title])=>'<section class="track"><h3>'+esc(title)+'</h3>'+list(nodes.filter(n=>n.tracks.includes(id)).map(n=>anchor(n.id)))+'</section>').join("");
  const sections=Object.entries(groups).map(([type,key])=>'<section id="'+key+'"><h2>'+names[type]+'</h2><div class="cards">'+catalog[key].map(card).join("")+'</div></section>').join("");
  const labs=list(catalog.labs.map(l=>link(l.id,"../../"+l.href)+" · "+esc(l.domain)+" · "+esc(l.evidence)));
  const courses=list(catalog.courses.map(c=>link(c.title,"../../"+c.href)));
  const operators=list(catalog.operators.map(o=>esc(o.kind)+" · "+esc(o.title)+" — "+esc(o.formula||"查看知识卡")));
  return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SeetheTruth Research Portal</title><style>body{font:16px/1.65 system-ui,sans-serif;color:#25313b;background:#f7f8fa;margin:0}main{max-width:1100px;margin:auto;padding:32px 20px}header{padding-bottom:20px;border-bottom:1px solid #ccd3db}h1{font-size:clamp(1.8rem,4vw,2.7rem);line-height:1.2}h2{margin-top:36px}h3{margin:0 0 8px}a{color:#235c9f;overflow-wrap:anywhere}a:focus-visible,summary:focus-visible{outline:2px solid #235c9f}nav{line-height:2.3}article,.track{background:white;border:1px solid #d9dee5;border-radius:10px;padding:16px;min-width:0;overflow-wrap:anywhere}.cards,.tracks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:12px}.muted{color:#586879;font-size:.86rem;margin:0}details{margin:12px 0}summary{cursor:pointer}p{margin:8px 0}ul{padding-left:1.2rem}article:target{outline:3px solid #6793c4}footer{margin:40px 0}</style></head><body><main><header><p class="muted">P0 · 知识目录骨架</p><h1>SeetheTruth</h1><p>个人 AI 科研认知门户 · 助理解、补背景、拓见解</p><nav aria-label="知识导航">'+nav+' · '+link("原生工作台","../../learn.html")+'</nav></header><h2>研究航道</h2><div class="tracks">'+tracks+'</div>'+sections+'<section id="runtime"><h2>原生资产目录</h2><details><summary>专项实验室 '+catalog.labs.length+'</summary>'+labs+'</details><details><summary>共享课程 '+catalog.courses.length+'</summary>'+courses+'</details><details><summary>已注册算子 '+catalog.operators.length+'</summary>'+operators+'</details><p>'+link("机器可读知识与资产索引","catalog.json")+'</p></section><footer>SeetheTruth · 研究与机理认知门户</footer></main></body></html>';
}
module.exports = { buildCatalog };

if (require.main === module) {
  const catalog=buildCatalog();
  const html=render(catalog);
  assert.ok(html.includes("SeetheTruth"),"Render portal identity");
  if(process.argv.includes("--check")) {
    console.log(JSON.stringify({mode:"check",knowledge:seed.nodes.length,relations:seed.relations.length,operators:catalog.operators.length,courses:catalog.courses.length,labs:catalog.labs.length},null,2));
  } else {
    const dist=path.join(root,"portal/dist-directory");
    fs.mkdirSync(dist,{recursive:true});
    fs.writeFileSync(path.join(dist,"catalog.json"),JSON.stringify(catalog,null,2)+"\n");
    fs.writeFileSync(path.join(dist,"index.html"),html+"\n");
    console.log("Portal built: portal/dist-directory/index.html and catalog.json");
  }
}
