#!/usr/bin/env python3
"""Append/replace H3 review and complete-model tower chapters in the offline lecture.

Requires lxml (available through $CODEX_PRIMARY_RUNTIME_PYTHON), Node, and the
portal's installed esbuild. No browser, network, Markdown renderer, or site build
is invoked. The source is the already compiled portal/dist tree.

Example, from the repository root::

    "$CODEX_PRIMARY_RUNTIME_PYTHON" portal/scripts/export-h3-review.py \
      --input /absolute/path/Wan-H3-Interactive.html \
      --output /absolute/path/Wan-H3-Interactive-updated.html \
      --source-ref feat/research-portal-paper-detail

The output can subsequently be used as --input. Generated chapter/navigation,
CSS, module, and manifest nodes are replaced, while the original eight chapter
DOMs and original script/style text are checked for exact preservation. Original
HTML whitespace/entity spelling may be normalized by lxml serialization.

The existing lecture's ordinary script assigns its Blob core URL to every
[data-runtime] element. New articles are inserted before that script; appended
ES modules therefore consume the same core. This exporter does not replace the
original runtime or its route handler. A small script sets the new overview hash
only when the URL has no hash; explicit old-chapter links keep their destination.
Explicit online reading links are allowed;
new executable code, styles, images, and fonts must be embedded.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote, unquote, urljoin, urlsplit

try:
    from lxml import etree, html
except ImportError as exc:
    raise SystemExit("lxml is required; run with $CODEX_PRIMARY_RUNTIME_PYTHON.") from exc


MARKER = "data-h3-review-export"
BASE_CHAPTERS = (
    "wan-information-flow", "wan-self-attention", "wan-cross-attention", "wan-ffn",
    "h3-input-loop", "h3-single-stream", "h3-ffn", "ffn-interventions",
)
SPECS = (
    ("", "h3-mechanism-review", "执行机制", "multimodal-diffusion-blocks.mdx"),
    ("geometry", "h3-geometry-review", "原生几何", "multimodal-token-geometry.mdx"),
    ("attention", "h3-attention-review", "稀疏读出", "multimodal-block-attention.mdx"),
    ("hardware", "h3-hardware-review", "逐块归约", "multimodal-attention-hardware.mdx"),
    ("timeline", "h3-timeline-review", "执行时间轴", "multimodal-functional-timeline.mdx"),
    ("@wan-h3-tower", "wan-h3-tower", "完整楼层图", "wan-h3-tower.mdx"),
    ("@wan-model-tower", "wan-model-tower", "Wan 逐层讲解", "wan-model-tower.mdx"),
    ("@h3-model-tower", "h3-model-tower", "H3 逐层讲解", "h3-model-tower.mdx"),
    ("@wan-h3-research-spectrum", "wan-h3-research-spectrum", "整模型研究谱", "wan-h3-research-spectrum.mdx"),
    ("@wan-h3-literature-audit", "wan-h3-literature-audit", "文献机制清查", "wan-h3-literature-audit.mdx"),
    ("@wan-h3-phase-recovery", "wan-h3-phase-recovery", "相位与功能恢复", "wan-h3-phase-recovery.mdx"),
    ("@h3-receiver-lookahead", "h3-receiver-lookahead", "真实接收者与稀疏方法", "h3-receiver-lookahead.mdx"),
)
IDREFS = ("for", "form", "list", "headers", "aria-labelledby", "aria-describedby",
          "aria-controls", "aria-owns", "aria-activedescendant", "aria-details",
          "aria-errormessage", "aria-flowto")
URL_RE = re.compile(r"url\(\s*(?P<quote>['\"]?)(?P<url>.*?)(?P=quote)\s*\)", re.S)
IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*)?(['\"])([^'\"]+)\1\s*\)?\s*;", re.I)
ORIGIN = "https://offline-export.invalid"

NODE_BUNDLE = r"""
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const config = JSON.parse(readFileSync(0, 'utf8'));
const { build } = await import(pathToFileURL(config.esbuild).href);
const entry = config.path ? { entryPoints: [config.path] }
  : { stdin: { contents: config.code, resolveDir: config.resolveDir,
      sourcefile: 'h3-review-inline.js', loader: 'js' } };
const result = await build({ ...entry, absWorkingDir: config.cwd, bundle: true,
  write: false, format: 'esm', platform: 'browser', target: 'es2022',
  charset: 'utf8', minify: true, legalComments: 'none', metafile: true,
  logLevel: 'silent' });
for (const output of Object.values(result.metafile.outputs)) {
  if (output.imports.some(item => item.external)) {
    throw Error('The generated module still has an external import.');
  }
}
process.stdout.write(JSON.stringify({ code: result.outputFiles[0].text,
  inputs: Object.keys(result.metafile.inputs).filter(name => !name.startsWith('<'))
    .map(name => resolve(config.cwd, name)) }));
"""


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def dom_digest(node) -> str:
    return digest(etree.tostring(node, method="html", encoding="utf-8", with_tail=False))


def parse_document(path: Path):
    parser = html.HTMLParser(encoding="utf-8", remove_comments=False)
    return html.document_fromstring(path.read_bytes(), parser=parser)


def remove_node(node):
    if node.getparent() is not None:
        node.getparent().remove(node)


def class_xpath(name: str) -> str:
    return f"contains(concat(' ', normalize-space(@class), ' '), ' {name} ')"


def safe_fragment(fragment: str) -> str:
    return unquote(fragment)


def namespace_article(article, chapter_id: str, occupied: set[str]):
    """Rename DOM IDs and IDREFs, including SVG paint references, not data keys."""
    mapping = {}
    for ordinal, heading in enumerate(article.xpath(".//h2"), start=1):
        if not heading.get("id"):
            heading.set("id", f"section-{ordinal}")
    nodes = ([article] if article.get("id") else []) + article.xpath(".//*[@id]")
    for node in nodes:
        old = node.get("id")
        if old in mapping:
            raise ValueError(f"Duplicate source ID in {chapter_id}: {old}")
        new = chapter_id if node is article else f"{chapter_id}--{old}"
        if new in occupied:
            raise ValueError(f"ID collision while exporting {chapter_id}: {new}")
        mapping[old] = new
        occupied.add(new)
        node.set("id", new)
    article.set("id", chapter_id)
    occupied.add(chapter_id)
    for node in article.iter():
        for attr in IDREFS:
            if node.get(attr):
                node.set(attr, " ".join(mapping.get(item, item) for item in node.get(attr).split()))
        for attr, value in list(node.attrib.items()):
            if "url(#" in value:
                node.set(attr, re.sub(r"url\(#([^)]+)\)",
                    lambda match: f"url(#{mapping.get(match[1], match[1])})", value))
    return mapping


class Exporter:
    def __init__(self, args):
        self.args = args
        self.repo = Path(__file__).resolve().parents[2]
        self.portal = self.repo / "portal"
        self.dist = args.dist.resolve()
        self.base = "/" + args.base_path.strip("/") + "/"
        self.assets: dict[str, str] = {}
        self.fallbacks: dict[str, str] = {}
        self.routes: dict[str, dict] = {}
        self.styles: list[str] = []
        self.modules: list[str] = []
        self.node = args.node or os.environ.get("CODEX_PRIMARY_RUNTIME_NODE") or shutil.which("node")
        self.esbuild = self.portal / "node_modules/esbuild/lib/main.js"
        if not self.node or not self.esbuild.is_file():
            raise ValueError("Node and portal/node_modules/esbuild are required for offline bundling.")

    def page_url(self, route: str) -> str:
        return ORIGIN + self.base + route.strip("/") + "/"

    def asset_path(self, value: str, base_url: str) -> Path:
        resolved = urlsplit(urljoin(base_url, value))
        if resolved.scheme not in ("http", "https") or resolved.netloc != urlsplit(ORIGIN).netloc:
            raise ValueError(f"An executable/style asset is not local: {value}")
        path = unquote(resolved.path)
        if not path.startswith(self.base):
            raise ValueError(f"Asset is outside the compiled portal base: {value}")
        candidate = (self.dist / path[len(self.base):]).resolve()
        if not candidate.is_relative_to(self.dist) or not candidate.is_file():
            raise ValueError(f"Compiled asset is missing: {candidate}")
        self.assets[candidate.relative_to(self.dist).as_posix()] = digest(candidate.read_bytes())
        return candidate

    def data_uri(self, value: str, base_url: str) -> str:
        if value.startswith(("data:", "#")):
            return value
        path = self.asset_path(value, base_url)
        mime = {".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf"}.get(path.suffix)
        mime = mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        fragment = urlsplit(value).fragment
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}" + (f"#{fragment}" if fragment else "")

    def inline_css(self, content: str, base_url: str, ids: dict | None = None) -> str:
        def imported(match):
            path = self.asset_path(match[2], base_url)
            return self.inline_css(path.read_text(), urljoin(base_url, match[2]), ids)
        content = IMPORT_RE.sub(imported, content)
        if re.search(r"@import\s", content):
            raise ValueError("An unsupported CSS @import remains; inline it in the source build.")
        def resource(match):
            value = match["url"].strip()
            if value.startswith("#") and ids:
                value = "#" + ids.get(value[1:], value[1:])
            return 'url("' + self.data_uri(value, base_url) + '")'
        return URL_RE.sub(resource, content)

    def bundle_module(self, script, page_file: Path, page_url: str):
        config = {"esbuild": str(self.esbuild), "cwd": str(self.portal)}
        if script.get("src"):
            config["path"] = str(self.asset_path(script.get("src"), page_url))
        else:
            config.update(code=script.text or "", resolveDir=str(page_file.parent))
        process = subprocess.run([self.node, "--input-type=module", "-e", NODE_BUNDLE],
            input=json.dumps(config), text=True, capture_output=True, cwd=self.portal, check=False)
        if process.returncode:
            raise ValueError(f"Module bundling failed for {page_file}:\n{process.stderr[-3000:]}")
        result = json.loads(process.stdout)
        for value in result["inputs"]:
            path = Path(value)
            if path.is_file() and path.is_relative_to(self.dist):
                self.assets[path.relative_to(self.dist).as_posix()] = digest(path.read_bytes())
        return result["code"]

    def source_url(self, route: str, note: str | None = None) -> str:
        tokens = route.strip("/").split("/")
        candidates = []
        if note:
            candidates.append(self.portal / "src/notes" / note)
        if len(tokens) == 2 and tokens[0] in ("questions", "papers"):
            candidates.append(self.portal / "src/notes" / (tokens[1] + ".mdx"))
        stem = self.portal / "src/pages" / route.strip("/")
        candidates.extend((stem.with_suffix(".astro"), stem.with_suffix(".mdx"), stem / "index.astro"))
        if tokens[0] == "tracks":
            candidates.append(self.portal / "knowledge/navigation.json")
        elif tokens[0] in ("papers", "concepts", "mechanisms", "questions", "instruments", "experiments"):
            candidates.append(self.portal / "knowledge/seed.json")
        candidates.extend((self.repo / route.strip("/"), self.portal / "README.md"))
        path = next((path.resolve() for path in candidates if path.is_file() and path.resolve().is_relative_to(self.repo)), None)
        if path is None:
            raise ValueError(f"Cannot locate a source fallback for {route}")
        relative = path.relative_to(self.repo).as_posix()
        return self.args.source_repo.rstrip("/") + "/blob/" + quote(self.args.source_ref, safe="/") + "/" + quote(relative, safe="/")

    def rewrite_links(self, article, route: str):
        page_url = self.page_url(route)
        for node in article.iter():
            for attr in ("href", "xlink:href", "{http://www.w3.org/1999/xlink}href"):
                value = node.get(attr)
                if value is None or not value:
                    continue
                parsed = urlsplit(value)
                if parsed.scheme or parsed.netloc:
                    continue
                resolved = urlsplit(urljoin(page_url, value))
                raw_path = unquote(resolved.path)
                target_route = raw_path[len(self.base):] if raw_path.startswith(self.base) else raw_path.lstrip("/")
                target_route = target_route.removesuffix("index.html").strip("/") + "/"
                target = self.routes.get(target_route)
                fragment = safe_fragment(resolved.fragment)
                if target and (not fragment or fragment in target["ids"]):
                    node.set(attr, "#" + (target["ids"][fragment] if fragment else target["id"]))
                else:
                    if node.tag not in ("a", "area"):
                        raise ValueError(f"Unresolved local reference in {route}: {value}")
                    source = self.source_url(target_route)
                    node.set(attr, source)
                    node.set("target", "_blank")
                    node.set("rel", "noopener noreferrer")
                    node.set("title", f"该链接目标不在本单文件中；打开可核查源码：{target_route}")
                    node.set("data-offline-link", "source")
                    self.fallbacks[route + " :: " + value] = source
            for attr in ("src", "poster"):
                if node.get(attr):
                    node.set(attr, self.data_uri(node.get(attr), page_url))
            if node.get("srcset"):
                raise ValueError("A new srcset requires an explicit offline image conversion.")
            if node.get("style") and "url(" in node.get("style"):
                node.set("style", self.inline_css(node.get("style"), page_url, self.routes[route]["ids"]))
            if node.get("data-runtime") is not None:
                node.set("data-runtime", "embedded:existing-blob-core")

    def prepare(self, original):
        for node in list(original.xpath(f"//*[@{MARKER}]")):
            remove_node(node)
        # Also replace the named chapters from an earlier export lacking markers.
        for _, chapter_id, _, _ in SPECS:
            for article in list(original.xpath(f'//*[@data-chapter and @id="{chapter_id}"]')):
                index = article.get("data-chapter")
                for item in original.xpath(f'//*[@data-link="{index}"]|//*[@data-toc="{index}"]'):
                    remove_node(item)
                remove_node(article)
        chapters = original.xpath("//*[@data-chapter]")
        if [chapter.get("id") for chapter in chapters] != list(BASE_CHAPTERS):
            raise ValueError("The input must contain the original eight lecture chapters in their original order.")
        for index, chapter in enumerate(chapters):
            if chapter.get("data-chapter") != str(index):
                raise ValueError("Original chapter indices must remain 0–7.")
        if not any("querySelectorAll('[data-runtime]')" in (script.text or "") and "URL.createObjectURL" in (script.text or "")
                   for script in original.xpath('//script[not(@type="module")]')):
            raise ValueError("The input's existing [data-runtime] Blob core assignment was not found.")
        for chapter in chapters:
            chapter_id = chapter.get("id")
            ids = {node.get("id"): node.get("id") for node in chapter.iter() if node.get("id")}
            for key, value in list(ids.items()):
                if key.startswith(chapter_id + "-"):
                    ids.setdefault(key[len(chapter_id) + 1:], value)
            self.routes[f"questions/{chapter_id}/"] = {"id": chapter_id, "ids": ids}
        return chapters

    def run(self):
        doc = parse_document(self.args.input)
        old_chapters = self.prepare(doc)
        baseline = {chapter.get("id"): dom_digest(chapter) for chapter in old_chapters}
        old_scripts = [digest(script.text or "") for script in doc.xpath("//script")]
        old_styles = [digest(style.text or "") for style in doc.xpath("//style")]
        main = old_chapters[0].getparent()
        chapter_nav = doc.xpath('//*[@data-link="0"]')[0].getparent()
        toc_nav = doc.xpath('//*[@data-toc="0"]')[0].getparent()
        occupied = {node.get("id") for node in doc.xpath("//*[@id]")}
        pages = []
        for subpath, chapter_id, label, note in SPECS:
            route = ("questions/" + subpath[1:] + "/") if subpath.startswith("@") else "questions/multimodal-diffusion-blocks/" + (subpath + "/" if subpath else "")
            path = self.dist / route / "index.html"
            if not path.is_file():
                raise ValueError(f"Missing compiled chapter: {path}. Build portal before exporting.")
            source = parse_document(path)
            articles = source.xpath(f"//main//article[{class_xpath('reader')}]")
            if len(articles) != 1:
                raise ValueError(f"Expected one main article.reader in {path}, got {len(articles)}")
            article = copy.deepcopy(articles[0])
            modules = source.xpath('//script[@type="module"]')
            for element in list(article.xpath(".//script|.//style|.//link")):
                remove_node(element)
            ids = namespace_article(article, chapter_id, occupied)
            self.routes[route] = {"id": chapter_id, "ids": ids}
            pages.append({"route": route, "path": path, "source": source, "article": article,
                          "id": chapter_id, "label": label, "note": note, "modules": modules})
        for index, page in enumerate(pages, start=8):
            article, route = page["article"], page["route"]
            article.set("data-chapter", str(index))
            article.set("hidden", "")
            article.set(MARKER, "chapter")
            self.rewrite_links(article, route)
            title = " ".join(article.xpath(".//h1")[0].text_content().split())
            tag = html.Element("div", {"class": "book-tag"})
            tag.text = f"模型讲义 · 第 {index + 1} 章 "
            source_link = html.Element("a", href=self.source_url(route, page["note"]), target="_blank", rel="noopener noreferrer")
            source_link.text = "源码讲义 ↗"
            tag.append(source_link)
            article.insert(0, tag)
            footer = html.Element("nav", {"class": "book-foot", "aria-label": "章节导航"})
            previous = BASE_CHAPTERS[-1] if index == 8 else pages[index - 9]["id"]
            previous_link = html.Element("a", href="#" + previous)
            previous_link.text = f"← 第 {index} 章"
            last_index = len(BASE_CHAPTERS) + len(pages) - 1
            next_id = pages[index - 7]["id"] if index < last_index else "wan-h3-tower"
            next_link = html.Element("a", href="#" + next_id)
            next_link.text = f"第 {index + 2} 章 →" if index < last_index else "返回完整楼层图 ↑"
            footer.extend((previous_link, next_link))
            article.append(footer)
            main.append(article)
            nav_link = html.Element("a", {"class": "book-chapter", "href": "#" + page["id"], "data-link": str(index), MARKER: "navigation"})
            label = html.Element("span")
            label.text = f"{index + 1:02d} · {page['label']}"
            label.tail = title
            nav_link.append(label)
            chapter_nav.append(nav_link)
            toc = html.Element("div", {"class": "book-sections", "data-toc": str(index), "hidden": "", MARKER: "toc"})
            toc_title = html.Element("h2")
            toc_title.text = "本章目录"
            toc.append(toc_title)
            for heading in article.xpath(".//h2"):
                anchor = html.Element("a", href="#" + heading.get("id"))
                anchor.text = " ".join(heading.text_content().split())
                toc.append(anchor)
            toc_nav.append(toc)
            for element in page["source"].xpath('//link[@rel="stylesheet"]|//style'):
                if element.tag == "link":
                    path = self.asset_path(element.get("href"), self.page_url(route))
                    css = self.inline_css(path.read_text(), urljoin(self.page_url(route), element.get("href")), self.routes[route]["ids"])
                else:
                    css = self.inline_css(element.text or "", self.page_url(route), self.routes[route]["ids"])
                if css not in self.styles:
                    self.styles.append(css)
            for module in page["modules"]:
                code = self.bundle_module(module, page["path"], self.page_url(route))
                if code not in self.modules:
                    self.modules.append(code)
        head = doc.find("head")
        first_old_style = head.xpath("./style")[0]
        # Existing single-file overrides stay later in the cascade.
        style = html.Element("style", {MARKER: "styles"})
        style.text = "\n".join(self.styles) + f"\n[{MARKER}=chapter]{{min-width:0}}\n[{MARKER}=chapter] h2{{scroll-margin-top:1.4rem}}\n[{MARKER}=chapter] .katex-display{{overflow-x:auto;overflow-y:hidden}}\n"
        head.insert(head.index(first_old_style), style)
        first_script = doc.xpath("//body/script")[0]
        entry = html.Element("script", {MARKER: "entry"})
        entry.text = "if(!location.hash){try{history.replaceState(null,'','#h3-receiver-lookahead')}catch{location.hash='h3-receiver-lookahead'}}"
        first_script.getparent().insert(first_script.getparent().index(first_script), entry)
        for code in self.modules:
            script = html.Element("script", {"type": "module", MARKER: "module"})
            script.text = re.sub(r"</script", r"<\\/script", code, flags=re.I)
            doc.find("body").append(script)
        manifest = {
            "schema": "seethetruth-h3-review-export-v1", "baseChapters": baseline,
            "chapters": [{"id": page["id"], "route": page["route"], "compiledSha256": digest(page["path"].read_bytes())} for page in pages],
            "assets": dict(sorted(self.assets.items())), "moduleCount": len(self.modules),
            "styleCount": len(self.styles), "sourceRepo": self.args.source_repo,
            "sourceRef": self.args.source_ref, "runtime": "original-single-file-blob-core",
            "onlineSourceFallbacks": dict(sorted(self.fallbacks.items())),
        }
        record = html.Element("script", {"type": "application/json", "id": "h3-review-export-manifest", MARKER: "manifest"})
        record.text = json.dumps(manifest, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
        doc.find("body").append(record)
        encoded = b"<!DOCTYPE html>\n" + etree.tostring(doc, method="html", encoding="utf-8")
        report = self.validate(encoded, baseline, old_scripts, old_styles)
        self.args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.args.output.parent, prefix=".h3-review-", suffix=".tmp", delete=False) as output:
            temp = Path(output.name)
            output.write(encoded)
        try:
            temp.replace(self.args.output)
        finally:
            temp.unlink(missing_ok=True)
        return {"output": str(self.args.output.resolve()), "bytes": len(encoded),
                "sha256": digest(encoded), **report, "inlineReviewModules": len(self.modules),
                "inlineReviewStyleSources": len(self.styles), "embeddedAssetCount": len(self.assets),
                "onlineSourceFallbacks": len(self.fallbacks)}

    def validate(self, encoded, baseline, old_scripts, old_styles):
        result = html.document_fromstring(encoded, parser=html.HTMLParser(encoding="utf-8"))
        chapters = result.xpath("//*[@data-chapter]")
        expected = len(BASE_CHAPTERS) + len(SPECS)
        if len(chapters) != expected:
            raise ValueError(f"Expected {expected} output chapters, got {len(chapters)}")
        for chapter in chapters[:8]:
            if dom_digest(chapter) != baseline[chapter.get("id")]:
                raise ValueError(f"An original chapter changed: {chapter.get('id')}")
        if [digest(script.text or "") for script in result.xpath(f"//script[not(@{MARKER})]")] != old_scripts:
            raise ValueError("Original script text was modified.")
        if [digest(style.text or "") for style in result.xpath(f"//style[not(@{MARKER})]")] != old_styles:
            raise ValueError("Original style text was modified.")
        all_ids = {node.get("id") for node in result.xpath("//*[@id]")}
        new_ids = [node.get("id") for chapter in chapters[8:] for node in chapter.iter() if node.get("id")]
        if len(new_ids) != len(set(new_ids)):
            raise ValueError("New chapter IDs are not unique.")
        for node in result.xpath(f"//*[@{MARKER}='chapter']//*|//*[@{MARKER}='navigation']|//*[@{MARKER}='toc']//a"):
            for attr in ("href", "xlink:href", "{http://www.w3.org/1999/xlink}href"):
                value = node.get(attr)
                if not value:
                    continue
                if value.startswith("#"):
                    if safe_fragment(value[1:]) not in all_ids:
                        raise ValueError(f"Broken output fragment: {value}")
                elif not urlsplit(value).scheme:
                    raise ValueError(f"A relative offline link remains: {value}")
            for attr in IDREFS:
                for target in (node.get(attr) or "").split():
                    if target not in all_ids:
                        raise ValueError(f"Unresolved {attr} reference: {target}")
            for attr in ("src", "poster"):
                if node.get(attr) and not node.get(attr).startswith("data:"):
                    raise ValueError(f"An unembedded content asset remains: {node.get(attr)}")
        for css in result.xpath(f"//style[@{MARKER}]/text()"):
            for match in URL_RE.finditer(css):
                if not match["url"].startswith(("data:", "#")):
                    raise ValueError(f"An unembedded CSS asset remains: {match['url']}")
        if result.xpath(f"//script[@{MARKER} and @src]"):
            raise ValueError("A generated script still has src.")
        chapter_links = result.xpath("//*[@data-link]")
        toc_groups = result.xpath("//*[@data-toc]")
        if len(chapter_links) != expected or len(toc_groups) != expected:
            raise ValueError(f"Chapter navigation and TOC groups must each have {expected} entries.")
        return {"chapters": len(chapters), "preservedChapters": len(BASE_CHAPTERS), "newChapters": len(SPECS),
                "chapterLinks": len(chapter_links), "tocGroups": len(toc_groups),
                "newSectionLinks": len(result.xpath(f"//*[@{MARKER}='toc']//a")),
                "newIds": len(new_ids), "brokenNewLocalLinks": 0,
                "preservedOriginalScripts": len(old_scripts), "preservedOriginalStyles": len(old_styles)}


def main():
    portal = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Original eight-chapter HTML, or a previous output")
    parser.add_argument("--output", type=Path, required=True, help="Destination standalone HTML")
    parser.add_argument("--dist", type=Path, default=portal / "dist", help="Already compiled Astro output")
    parser.add_argument("--base-path", default="/portal/dist/", help="Public base used by that Astro build")
    parser.add_argument("--source-repo", default="https://github.com/Qesire/SeetheTruth")
    parser.add_argument("--source-ref", default="feat/research-portal-paper-detail", help="Published Git ref for source-only fallback links; use the final commit SHA for a fixed handoff")
    parser.add_argument("--node", help="Node executable; defaults to primary runtime or PATH")
    args = parser.parse_args()
    try:
        report = Exporter(args).run()
    except (ValueError, OSError, etree.ParserError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"H3 review export failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
