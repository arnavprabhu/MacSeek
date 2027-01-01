import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.resolve(__dirname, "../web/index.html");
const html = fs.readFileSync(htmlPath, "utf8");

function loadMarkdownHelpers(sourceHtml) {
  const startMarker = "// ---------- markdown";
  const endMarker = "// ---------- transcript";
  const startIdx = sourceHtml.indexOf(startMarker);
  const endIdx = sourceHtml.indexOf(endMarker);
  assert.ok(startIdx !== -1 && endIdx !== -1 && endIdx > startIdx, "Expected markdown parser section in web/index.html");
  const snippet = sourceHtml.slice(startIdx, endIdx);
  const sandbox = {};
  vm.createContext(sandbox);
  vm.runInContext(`"use strict";\n${snippet}\nglobalThis.__exports = { esc, inline, md, normalizeMdText, findCommittedMdBoundary };`, sandbox, {
    filename: "web/index.html",
  });
  return sandbox.__exports;
}

const { esc, inline, md, normalizeMdText, findCommittedMdBoundary } = loadMarkdownHelpers(html);

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

// 1. Inline code containing bold asterisks
test("protects bold asterisks inside inline code", () => {
  assert.equal(
    md("Use `**not bold**` and **actual bold**"),
    "<p>Use <code>**not bold**</code> and <b>actual bold</b></p>"
  );
});

// 2. Inline code containing italic / pointer asterisks
test("protects italic and pointer asterisks inside inline code", () => {
  assert.equal(
    md("C pointer `*ptr = a * b` vs *italic*"),
    "<p>C pointer <code>*ptr = a * b</code> vs <i>italic</i></p>"
  );
  assert.equal(
    md("Compare `a * b` and `c * d`"),
    "<p>Compare <code>a * b</code> and <code>c * d</code></p>"
  );
});

// 3. Inline code containing Markdown link syntax
test("protects link syntax inside inline code", () => {
  assert.equal(
    md("Literal `[docs](https://example.com)` and [live](https://example.com)"),
    '<p>Literal <code>[docs](https://example.com)</code> and <a href="https://example.com" target="_blank" rel="noopener noreferrer">live</a></p>'
  );
});

// 4. Tilde fenced code blocks
test("parses tilde fenced code blocks", () => {
  const src = "~~~python\ndef f(x):\n    return x * 2\n~~~";
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">python</span><button type="button" data-act="copy-code">COPY</button></div><code>def f(x):\n    return x * 2</code></pre>'
  );
});

// 5. Indented fenced code blocks (up to 3 leading spaces)
test("parses indented fenced code blocks with up to 3 leading spaces", () => {
  const src = "   ```js\nconst x = 1;\n   ```";
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">js</span><button type="button" data-act="copy-code">COPY</button></div><code>const x = 1;</code></pre>'
  );
  const srcTilde = "  ~~~sh\necho hi\n  ~~~";
  assert.equal(
    md(srcTilde),
    '<pre><div class="pre-head"><span class="lang">sh</span><button type="button" data-act="copy-code">COPY</button></div><code>echo hi</code></pre>'
  );
});

// 6. Code fence language tags containing #, ., +, -
test("preserves language tags containing #, ., +, and -", () => {
  assert.equal(
    md("```c#\nvar x = 1;\n```"),
    '<pre><div class="pre-head"><span class="lang">c#</span><button type="button" data-act="copy-code">COPY</button></div><code>var x = 1;</code></pre>'
  );
  assert.equal(
    md("```vb.net\nDim x = 1\n```"),
    '<pre><div class="pre-head"><span class="lang">vb.net</span><button type="button" data-act="copy-code">COPY</button></div><code>Dim x = 1</code></pre>'
  );
  assert.equal(
    md("```objective-c++\nint main() {}\n```"),
    '<pre><div class="pre-head"><span class="lang">objective-c++</span><button type="button" data-act="copy-code">COPY</button></div><code>int main() {}</code></pre>'
  );
});

// 7. Nested fences require matching closing character and minimum length
test("keeps nested fences intact until matching outer closing fence", () => {
  const src = [
    "````markdown",
    "```js",
    "console.log('hi');",
    "```",
    "~~~",
    "````",
  ].join("\n");
  assert.equal(
    md(src),
    '<pre><div class="pre-head"><span class="lang">markdown</span><button type="button" data-act="copy-code">COPY</button></div><code>```js\nconsole.log(&#39;hi&#39;);\n```\n~~~</code></pre>'
  );
});

// 8. Headings offset to h3 through h6 (clamped at h6)
test("offsets Markdown headings (# through ######) to h3 through h6", () => {
  assert.equal(md("# Level One"), "<h3>Level One</h3>");
  assert.equal(md("## Level Two"), "<h4>Level Two</h4>");
  assert.equal(md("### Level Three"), "<h5>Level Three</h5>");
  assert.equal(md("#### Level Four"), "<h6>Level Four</h6>");
  assert.equal(md("##### Level Five"), "<h6>Level Five</h6>");
  assert.equal(md("###### Level Six"), "<h6>Level Six</h6>");
  assert.equal(md("> # Quoted Heading"), "<blockquote><h3>Quoted Heading</h3></blockquote>");
  assert.equal(md("####### Seven hashes stay paragraph"), "<p>####### Seven hashes stay paragraph</p>");
});

// 9. Nested and mixed lists
test("renders nested unordered, ordered, and mixed lists", () => {
  const nestedUl = [
    "- parent",
    "  - child 1",
    "  - child 2",
    "- sibling",
  ].join("\n");
  assert.equal(
    md(nestedUl),
    "<ul><li>parent<ul><li>child 1</li><li>child 2</li></ul></li><li>sibling</li></ul>"
  );

  const mixedNested = [
    "1. first",
    "   - bullet a",
    "   - bullet b",
    "2. second",
    "   1. sub 1",
  ].join("\n");
  assert.equal(
    md(mixedNested),
    "<ol><li>first<ul><li>bullet a</li><li>bullet b</li></ul></li><li>second<ol><li>sub 1</li></ol></li></ol>"
  );

  const siblingSwitch = [
    "- bullet",
    "1. numbered",
  ].join("\n");
  assert.equal(
    md(siblingSwitch),
    "<ul><li>bullet</li></ul><ol><li>numbered</li></ol>"
  );
});

// 10. Multi-paragraph blockquotes and quoted lists
test("renders multi-paragraph blockquotes and quoted lists recursively", () => {
  const src = [
    "> First paragraph",
    ">",
    "> Second paragraph",
    "> - item 1",
    "> - item 2",
  ].join("\n");
  assert.equal(
    md(src),
    "<blockquote><p>First paragraph</p><p>Second paragraph</p><ul><li>item 1</li><li>item 2</li></ul></blockquote>"
  );
});

// 11. Pipe tables after paragraph text and wrapped in .table-wrap
test("terminates paragraphs before pipe tables and wraps tables in .table-wrap", () => {
  const src = [
    "Benchmark summary:",
    "| Metric | Value |",
    "| --- | ---: |",
    "| Prefill | `499 * 1` |",
    "| Decode | 25.7 |",
  ].join("\n");
  assert.equal(
    md(src),
    '<p>Benchmark summary:</p><div class="table-wrap"><table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead><tbody><tr><td>Prefill</td><td><code>499 * 1</code></td></tr><tr><td>Decode</td><td>25.7</td></tr></tbody></table></div>'
  );
  const headerOnly = [
    "| A | B |",
    "| --- | --- |",
  ].join("\n");
  assert.equal(
    md(headerOnly),
    '<div class="table-wrap"><table><thead><tr><th scope="col">A</th><th scope="col">B</th></tr></thead></table></div>'
  );
});

// 12. Streaming partial/unclosed fences
test("closes unclosed streaming code fences cleanly at end of input", () => {
  assert.equal(
    md("Streaming:\n```cpp\nint x = 0;\nif (x < 1)"),
    '<p>Streaming:</p><pre><div class="pre-head"><span class="lang">cpp</span><button type="button" data-act="copy-code">COPY</button></div><code>int x = 0;\nif (x &lt; 1)</code></pre>'
  );
  assert.equal(
    md("~~~c#\nConsole.WriteLine(1);"),
    '<pre><div class="pre-head"><span class="lang">c#</span><button type="button" data-act="copy-code">COPY</button></div><code>Console.WriteLine(1);</code></pre>'
  );
});

// 13. Nested blockquotes and recursion depth cap
test("renders nested blockquotes and caps deep nesting without stack overflow", () => {
  const nested = "> Outer\n> > Inner\n> > > Deep";
  assert.equal(
    md(nested),
    "<blockquote><p>Outer</p><blockquote><p>Inner</p><blockquote><p>Deep</p></blockquote></blockquote></blockquote>"
  );

  const deep = "> ".repeat(64) + "leaf";
  const rendered = md(deep);
  assert.ok(rendered.startsWith("<blockquote>"));
  assert.ok(rendered.includes("leaf"));
  const openCount = (rendered.match(/<blockquote>/g) || []).length;
  const closeCount = (rendered.match(/<\/blockquote>/g) || []).length;
  assert.equal(openCount, closeCount);
  assert.ok(openCount <= 17, `Expected bounded blockquote depth, got ${openCount}`);
});

// 14. Paragraph termination before tilde fences, indented fences, H5/H6, and horizontal rules
test("stops paragraphs before tilde fences, indented fences, H5/H6, and horizontal rules", () => {
  assert.equal(
    md("Intro\n~~~ts\nconst a = 1;\n~~~"),
    '<p>Intro</p><pre><div class="pre-head"><span class="lang">ts</span><button type="button" data-act="copy-code">COPY</button></div><code>const a = 1;</code></pre>'
  );
  assert.equal(
    md("Intro\n  ```sh\nls\n  ```"),
    '<p>Intro</p><pre><div class="pre-head"><span class="lang">sh</span><button type="button" data-act="copy-code">COPY</button></div><code>ls</code></pre>'
  );
  assert.equal(
    md("Intro\n##### Subheading\n###### Minor"),
    "<p>Intro</p><h6>Subheading</h6><h6>Minor</h6>"
  );
  assert.equal(
    md("Above\n---\nBelow"),
    "<p>Above</p><hr><p>Below</p>"
  );
});

// 15. HTML escaping and https?: link filtering
test("escapes HTML in body and code spans and blocks non-http(s) links", () => {
  assert.equal(
    md("`<script>alert(1)</script>` and <b>raw</b>"),
    "<p><code>&lt;script&gt;alert(1)&lt;/script&gt;</code> and &lt;b&gt;raw&lt;/b&gt;</p>"
  );
  assert.equal(
    md("[click](javascript:alert(1))"),
    "<p>[click](javascript:alert(1))</p>"
  );
  assert.equal(
    inline(esc("**`code`** and [`link`](https://example.com)")),
    '<b><code>code</code></b> and <a href="https://example.com" target="_blank" rel="noopener noreferrer"><code>link</code></a>'
  );
});

// 16. Private-use Unicode sentinel collision safety and $ replacement safety
test("handles literal private-use sentinels and $ replacement patterns safely", () => {
  assert.equal(
    md("Literal \uE000C0\uE000 and `$& $1 $$`"),
    "<p>Literal \uE000C0\uE000 and <code>$&amp; $1 $$</code></p>"
  );
});

// 17. Multi-backtick inline code spans
test("supports multi-backtick inline code containing single backticks", () => {
  assert.equal(
    md("Use ``a ` b * c`` here"),
    "<p>Use <code>a ` b * c</code> here</p>"
  );
});

// 18. CSS and zero-CDN guardrails in web/index.html
test("includes h5/h6 styles, .table-wrap horizontal scroll, and zero external CDNs", () => {
  assert.match(html, /\.body h1,\s*\.body h2,\s*\.body h3,\s*\.body h4,\s*\.body h5,\s*\.body h6\s*\{/);
  assert.match(html, /\.body \.table-wrap\s*\{[^}]*overflow-x:\s*auto/);
  assert.match(html, /\.body table\s*\{[^}]*margin:\s*0\s*;/);
  assert.doesNotMatch(html, /<link\b[^>]*rel=["']stylesheet["']/i);
  assert.doesNotMatch(html, /<script\b[^>]*\bsrc=/i);
});

// Helper: simulate incremental streaming with findCommittedMdBoundary across arbitrary chunk boundaries
function streamRenderIncremental(src, chunks) {
  let acc = "";
  let committedLen = 0;
  let committedPrefix = "";
  let committedHtml = "";
  let tailHtml = "";
  let commitEvents = 0;
  let parsedChars = 0;
  for (const chunk of chunks) {
    acc += chunk;
    const norm = normalizeMdText(acc);
    assert.ok(norm.startsWith(committedPrefix), "Normalized stream must always preserve committedPrefix");
    const next = findCommittedMdBoundary(norm, committedLen);
    assert.ok(next >= committedLen, "Committed boundary must be monotonic");
    if (next > committedLen) {
      const slice = norm.slice(committedLen, next);
      parsedChars += slice.length;
      committedHtml += md(slice);
      committedLen = next;
      committedPrefix = norm.slice(0, next);
      commitEvents++;
    }
    const tail = norm.slice(committedLen);
    parsedChars += tail.length;
    tailHtml = tail ? md(tail) : "";
  }
  return { html: committedHtml + tailHtml, committedLen, commitEvents, parsedChars };
}

function splitFixed(s, size) {
  const out = [];
  for (let i = 0; i < s.length; i += size) out.push(s.slice(i, i + size));
  return out;
}

// 19. Incremental chunked streaming parity across all markdown block constructs
test("incremental block freezing matches full md() across all block types and chunk sizes", () => {
  const doc = [
    "# Title Heading",
    "## Subtitle with **bold** and `code`",
    "First paragraph line 1",
    "First paragraph line 2 with [link](https://example.com).",
    "",
    "---",
    "",
    "```js",
    "function add(a, b) {",
    "  return a + b;",
    "}",
    "```",
    "",
    "````markdown",
    "```ts",
    "const nested = true;",
    "```",
    "````",
    "",
    "- item 1",
    "  - nested a",
    "  - nested b",
    "- item 2",
    "1. ordered 1",
    "2. ordered 2",
    "",
    "> Quote paragraph 1",
    ">",
    "> > Nested quote",
    "> - quoted item",
    "",
    "Table directly after paragraph:",
    "| Metric | Value |",
    "| --- | ---: |",
    "| Prefill | `500` |",
    "| Decode | 25.7 |",
    "",
    "Pipe line not a table:",
    "| just pipes |",
    "normal next line",
    "",
    "~~~py",
    "print('tilde fence')",
    "~~~",
    "Trailing paragraph without newline",
  ].join("\n");

  const expected = md(doc);
  for (const chunkSize of [1, 3, 7, 19, 64]) {
    const res = streamRenderIncremental(doc, splitFixed(doc, chunkSize));
    assert.equal(res.html, expected, `Parity mismatch at chunkSize=${chunkSize}`);
    assert.ok(res.commitEvents >= 8, `Expected multiple committed blocks at chunkSize=${chunkSize}, got ${res.commitEvents}`);
  }
});

// 20. CRLF and CR line endings with splits inside \r\n
test("handles CRLF and CR line endings cleanly even when chunks split inside \\r\\n", () => {
  const crlfDoc = [
    "# Heading",
    "Paragraph one.",
    "",
    "```sh",
    "echo hi",
    "```",
    "",
    "| A | B |",
    "| --- | --- |",
    "| 1 | 2 |",
    "",
    "Final line",
  ].join("\r\n");

  // Force splits right between \r and \n by streaming 1 char at a time, plus 2-char and 5-char chunks
  for (const chunkSize of [1, 2, 5]) {
    const res = streamRenderIncremental(crlfDoc, splitFixed(crlfDoc, chunkSize));
    assert.equal(res.html, md(crlfDoc), `CRLF parity mismatch at chunkSize=${chunkSize}`);
  }

  // Standalone CR endings
  const crDoc = "# CR Heading\rLine 1\r\r- a\r- b\r\rEnd";
  for (const chunkSize of [1, 3]) {
    const res = streamRenderIncremental(crDoc, splitFixed(crDoc, chunkSize));
    assert.equal(res.html, md(crDoc), `CR parity mismatch at chunkSize=${chunkSize}`);
  }
});

// 21. Incomplete closing fence line and table header lookahead stay in trailing slice
test("keeps unterminated closing fence lines and table headers in trailing slice", () => {
  // Closing fence without trailing newline might still receive extra chars (turning it into code, not a close)
  const partialFence = "```js\nconst x = 1;\n```";
  assert.equal(findCommittedMdBoundary(partialFence, 0), 0);
  const falseClose = streamRenderIncremental(partialFence + "not-a-close\n```\n", [
    "```js\nconst x = 1;\n```",
    "not-a-close\n",
    "```\n",
  ]);
  assert.equal(falseClose.html, md("```js\nconst x = 1;\n```not-a-close\n```\n"));

  // Table header without separator line yet must not be committed prematurely
  const headerOnly = "| Col A | Col B |\n";
  assert.equal(findCommittedMdBoundary(headerOnly, 0), 0);
  const tableStream = streamRenderIncremental(
    "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |\n\nAfter",
    ["| Col A | Col B |\n", "| --- | --- |\n", "| 1 | 2 |\n", "\nAfter"]
  );
  assert.equal(tableStream.html, md("| Col A | Col B |\n| --- | --- |\n| 1 | 2 |\n\nAfter"));
});

let passed = 0;
for (const { name, fn } of tests) {
  try {
    fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    console.error(`FAIL  ${name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

console.log(`\n${passed}/${tests.length} tests passed`);
