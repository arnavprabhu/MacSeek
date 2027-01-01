import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

const CHECKED_DOCS = ["CONTRIBUTING.md", "SPEC.md"];

/**
 * Compute GitHub-flavored Markdown heading slug for a heading text.
 */
function slugifyHeading(rawHeading) {
  let text = rawHeading.trim();
  // Strip optional closing hashes
  text = text.replace(/\s+#+\s*$/, "");
  // Unwrap inline links [label](url) -> label
  text = text.replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1");
  // Strip backticks and emphasis markers
  text = text.replace(/`([^`]*)`/g, "$1");
  text = text.replace(/[*_~]/g, "");
  text = text.toLowerCase();
  // GitHub slugger keeps Unicode letters/numbers, spaces, hyphens, underscores
  text = text.replace(/[^\p{L}\p{N} _-]/gu, "");
  text = text.replace(/ /g, "-");
  return text;
}

/**
 * Extract all GitHub-style heading anchor slugs from a Markdown file,
 * ignoring fenced code blocks.
 */
function extractHeadingSlugs(markdownText) {
  const slugs = new Set();
  const counts = new Map();
  const lines = markdownText.split(/\r?\n/);
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;

  for (const line of lines) {
    const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      if (!inFence) {
        inFence = true;
        fenceChar = marker[0];
        fenceLen = marker.length;
      } else if (marker[0] === fenceChar && marker.length >= fenceLen) {
        inFence = false;
      }
      continue;
    }
    if (inFence) continue;

    const headingMatch = line.match(/^\s{0,3}#{1,6}\s+(.+)$/);
    if (!headingMatch) continue;

    const base = slugifyHeading(headingMatch[1]);
    if (!base) continue;
    const prev = counts.get(base) || 0;
    counts.set(base, prev + 1);
    slugs.add(prev === 0 ? base : `${base}-${prev}`);
  }
  return slugs;
}

/**
 * Extract all Markdown links [label](target) outside fenced code blocks and inline code.
 */
function extractMarkdownLinks(markdownText) {
  const links = [];
  const lines = markdownText.split(/\r?\n/);
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      if (!inFence) {
        inFence = true;
        fenceChar = marker[0];
        fenceLen = marker.length;
      } else if (marker[0] === fenceChar && marker.length >= fenceLen) {
        inFence = false;
      }
      continue;
    }
    if (inFence) continue;

    // Strip inline code spans so literal examples like `[foo](bar)` are ignored.
    const sanitized = line.replace(/`[^`]*`/g, "");
    const linkRe = /!?\[[^\]]*\]\(([^)]+)\)/g;
    let m;
    while ((m = linkRe.exec(sanitized)) !== null) {
      let target = m[1].trim();
      // Strip optional title ("..." or '...')
      target = target.replace(/\s+(?:"[^"]*"|'[^']*')\s*$/, "").trim();
      // Strip optional angle brackets <...>
      if (target.startsWith("<") && target.endsWith(">")) {
        target = target.slice(1, -1).trim();
      }
      if (target) {
        links.push({ line: i + 1, target });
      }
    }
  }
  return links;
}

/**
 * Parse MACSEEK_* CMake options and cache variables from CMakeLists.txt.
 */
function extractCMakeOptions(cmakeText) {
  const opts = new Set();
  const optionRe = /^\s*option\(\s*(MACSEEK_[A-Z0-9_]+)\b/gm;
  const cacheRe = /^\s*set\(\s*(MACSEEK_[A-Z0-9_]+)\b[^)]*\bCACHE\b/gm;
  let m;
  while ((m = optionRe.exec(cmakeText)) !== null) opts.add(m[1]);
  while ((m = cacheRe.exec(cmakeText)) !== null) opts.add(m[1]);
  return [...opts].sort();
}

/**
 * Recursively collect files ending with suffix under a directory.
 */
function walkCppFiles(dirPath) {
  const out = [];
  if (!fs.existsSync(dirPath)) return out;
  for (const entry of fs.readdirSync(dirPath, { withFileTypes: true })) {
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkCppFiles(full));
    } else if (entry.isFile() && entry.name.endsWith(".cpp")) {
      out.push(full);
    }
  }
  return out;
}

/**
 * Resolve all macseek_core .cpp source files declared in CMakeLists.txt CORE_SRCS.
 */
function resolveCoreSources(cmakeText) {
  const files = new Set();

  const globMatch = cmakeText.match(/file\(\s*GLOB_RECURSE\s+CORE_SRCS\b([^)]*)\)/s);
  assert.ok(globMatch, "Expected file(GLOB_RECURSE CORE_SRCS ...) in CMakeLists.txt");
  const globPatternRe = /\$\{CMAKE_SOURCE_DIR\}\/([^\s)]+?)\/\*\.cpp/g;
  let m;
  while ((m = globPatternRe.exec(globMatch[1])) !== null) {
    const absDir = path.join(REPO_ROOT, m[1]);
    for (const full of walkCppFiles(absDir)) {
      files.add(path.relative(REPO_ROOT, full).split(path.sep).join("/"));
    }
  }

  const appendRe = /list\(\s*APPEND\s+CORE_SRCS\b([^)]*)\)/gs;
  while ((m = appendRe.exec(cmakeText)) !== null) {
    const explicitRe = /\$\{CMAKE_SOURCE_DIR\}\/([^\s)]+\.cpp)/g;
    let em;
    while ((em = explicitRe.exec(m[1])) !== null) {
      files.add(em[1]);
    }
  }

  assert.ok(files.size > 0, "Expected non-empty macseek_core source list from CMakeLists.txt");
  return [...files].sort();
}

/**
 * Parse Section 4 code layout block in SPEC.md into a map of `src/<dir>/` -> block text.
 */
function parseSpecLayoutBlock(specText) {
  const sec4Start = specText.indexOf("## 4. Code layout and interfaces");
  assert.notEqual(sec4Start, -1, "Expected '## 4. Code layout and interfaces' section in SPEC.md");
  const afterSec4 = specText.slice(sec4Start);
  const blockMatch = afterSec4.match(/```\s*\n([\s\S]*?)\n```/);
  assert.ok(blockMatch, "Expected fenced code layout block in SPEC.md Section 4");

  const dirSections = new Map();
  let currentDir = null;
  for (const line of blockMatch[1].split(/\r?\n/)) {
    const dirMatch = line.match(/^([a-zA-Z0-9_/-]+\/)\s+(.*)$/);
    if (dirMatch) {
      currentDir = dirMatch[1];
      dirSections.set(currentDir, dirMatch[2]);
    } else if (currentDir) {
      dirSections.set(currentDir, `${dirSections.get(currentDir)}\n${line}`);
    }
  }
  return dirSections;
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isSourceDocumentedInDirSection(dirText, fileName) {
  const ext = path.extname(fileName);
  const stem = path.basename(fileName, ext);
  const escapedStem = escapeRegExp(stem);
  const escapedName = escapeRegExp(fileName);

  // Match exact filename (e.g. arch_support.cpp), wildcard (e.g. http.*),
  // slash-paired (e.g. cli.hpp/.cpp), or brace-paired (e.g. vision_pipeline.{hpp,cpp}).
  const patterns = [
    new RegExp(`(^|[^A-Za-z0-9_./-])${escapedName}(?![A-Za-z0-9_])`),
    new RegExp(`(^|[^A-Za-z0-9_./-])${escapedStem}\\.\\*`),
    new RegExp(`(^|[^A-Za-z0-9_./-])${escapedStem}\\.hpp\\/\\.cpp(?![A-Za-z0-9_])`),
    new RegExp(`(^|[^A-Za-z0-9_./-])${escapedStem}\\.\\{[^}]*cpp[^}]*\\}`),
  ];
  return patterns.some((re) => re.test(dirText));
}

test("CONTRIBUTING.md and SPEC.md have no broken local links or heading anchors", () => {
  const slugCache = new Map();
  const getSlugs = (absFile) => {
    if (!slugCache.has(absFile)) {
      slugCache.set(absFile, extractHeadingSlugs(fs.readFileSync(absFile, "utf8")));
    }
    return slugCache.get(absFile);
  };

  const errors = [];
  for (const relDoc of CHECKED_DOCS) {
    const absDoc = path.join(REPO_ROOT, relDoc);
    const content = fs.readFileSync(absDoc, "utf8");
    const links = extractMarkdownLinks(content);

    for (const { line, target } of links) {
      if (/^(?:https?:|mailto:|tel:)/i.test(target)) continue;

      const hashIdx = target.indexOf("#");
      const filePart = hashIdx === -1 ? target : target.slice(0, hashIdx);
      const anchorPart = hashIdx === -1 ? "" : decodeURIComponent(target.slice(hashIdx + 1));

      const targetAbs = filePart
        ? path.resolve(path.dirname(absDoc), filePart)
        : absDoc;

      if (!fs.existsSync(targetAbs)) {
        errors.push(`${relDoc}:${line}: broken local link '${target}' (file not found: ${path.relative(REPO_ROOT, targetAbs)})`);
        continue;
      }

      if (anchorPart) {
        const targetSlugs = getSlugs(targetAbs);
        if (!targetSlugs.has(anchorPart)) {
          errors.push(
            `${relDoc}:${line}: broken heading anchor '${target}' (anchor '#${anchorPart}' not found in ${path.relative(REPO_ROOT, targetAbs)})`
          );
        }
      }
    }
  }

  assert.equal(errors.length, 0, `Broken documentation links/anchors found:\n  - ${errors.join("\n  - ")}`);
});

test("CMake MACSEEK_* options are documented in CONTRIBUTING.md and SPEC.md", () => {
  const cmakeText = fs.readFileSync(path.join(REPO_ROOT, "CMakeLists.txt"), "utf8");
  const options = extractCMakeOptions(cmakeText);

  assert.ok(options.includes("MACSEEK_BUILD_METAL"), "Expected MACSEEK_BUILD_METAL in CMakeLists.txt");
  assert.ok(options.includes("MACSEEK_REQUIRE_NODE_TESTS"), "Expected MACSEEK_REQUIRE_NODE_TESTS in CMakeLists.txt");
  assert.ok(options.includes("MACSEEK_APPLE_MCPU"), "Expected MACSEEK_APPLE_MCPU in CMakeLists.txt");

  const errors = [];
  for (const relDoc of CHECKED_DOCS) {
    const content = fs.readFileSync(path.join(REPO_ROOT, relDoc), "utf8");
    for (const opt of options) {
      const re = new RegExp(`(?:^|[^A-Za-z0-9_]|-D)${escapeRegExp(opt)}\\b`);
      if (!re.test(content)) {
        errors.push(`${relDoc}: missing CMake option '${opt}' (declared in CMakeLists.txt)`);
      }
    }
  }

  assert.equal(errors.length, 0, `Undocumented CMake options found:\n  - ${errors.join("\n  - ")}`);
});

test("SPEC.md Section 4 layout documents every macseek_core source file", () => {
  const cmakeText = fs.readFileSync(path.join(REPO_ROOT, "CMakeLists.txt"), "utf8");
  const specText = fs.readFileSync(path.join(REPO_ROOT, "SPEC.md"), "utf8");

  const coreFiles = resolveCoreSources(cmakeText);
  const dirSections = parseSpecLayoutBlock(specText);

  const missing = [];
  for (const relFile of coreFiles) {
    const dirKey = `${path.posix.dirname(relFile)}/`;
    const fileName = path.posix.basename(relFile);
    const dirText = dirSections.get(dirKey);

    if (!dirText) {
      missing.push(`${relFile} (missing directory section '${dirKey}' in SPEC.md Section 4 layout)`);
      continue;
    }

    if (!isSourceDocumentedInDirSection(dirText, fileName)) {
      missing.push(`${relFile} (not listed under '${dirKey}' in SPEC.md Section 4 layout)`);
    }
  }

  assert.equal(
    missing.length,
    0,
    `Undocumented macseek_core source files in SPEC.md Section 4:\n  - ${missing.join("\n  - ")}`
  );
});
