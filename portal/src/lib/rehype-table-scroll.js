/* Wrap every Markdown table in a horizontally scrollable frame.
   Component tables already sit in their own scroll container and are skipped. */

const hasClass = (node, name) =>
  Array.isArray(node.properties?.className) && node.properties.className.includes(name);

export default function rehypeTableScroll() {
  return (tree) => {
    const walk = (parent, framed) => {
      if (!Array.isArray(parent.children)) return;
      for (let index = 0; index < parent.children.length; index++) {
        const child = parent.children[index];
        if (child.type !== 'element') continue;
        if (child.tagName === 'table' && !framed) {
          parent.children[index] = {
            type: 'element',
            tagName: 'div',
            properties: { className: ['table-scroll'] },
            children: [child],
          };
          continue;
        }
        walk(child, framed || hasClass(child, 'research-comparison') || hasClass(child, 'table-scroll'));
      }
    };
    walk(tree, false);
  };
}
