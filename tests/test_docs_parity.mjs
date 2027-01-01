import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

const CHECKED_DOCS = ["CONTRIBUTING.md", "SPEC.md"];
const CMAKE_OPTIONS_DOC = "CONTRIBUTING.md";
const KNOWN_FILE_EXTENSIONS = new Set([
  "cpp",
  "hpp",
  "h",
  "mm",
  "metal",
  "inc",
  "py",
  "sh",
  "md",
]);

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

function splitTopLevelCommas(text) {
  const parts = [];
  let current = "";
  let braceDepth = 0;
  for (const ch of text) {
    if (ch === "{") {
      braceDepth++;
    } else if (ch === "}" && braceDepth > 0) {
      braceDepth--;
    }
    if (ch === "," && braceDepth === 0) {
      parts.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  parts.push(current);
  return parts;
}

function cleanLayoutToken(raw) {
  let token = raw;
  for (;;) {
    if (token.length > 2 && token.startsWith("`") && token.endsWith("`")) {
      token = token.slice(1, -1);
    } else if (token.length > 2 && token.startsWith('"') && token.endsWith('"')) {
      token = token.slice(1, -1);
    } else if (token.length > 2 && token.startsWith("'") && token.endsWith("'")) {
      token = token.slice(1, -1);
    } else if (token.length > 2 && token.startsWith("(") && token.endsWith(")")) {
      token = token.slice(1, -1);
    } else {
      break;
    }
  }
  // Strip trailing prose punctuation (e.g. close paren from a multi-word parenthetical).
  return token.replace(/[),;:]+$/, "");
}

function globToRegExp(glob) {
  const escaped = glob.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*");
  return new RegExp(`^${escaped}$`);
}

function fileExists(candidate) {
  if (!fs.existsSync(candidate)) return false;
  return fs.statSync(candidate).isFile();
}

function checkListedFile(ref, dirKey, errors) {
  const candidates = [path.join(REPO_ROOT, dirKey, ref)];
  if (ref.includes("/")) {
    candidates.push(path.join(REPO_ROOT, ref));
  }
  if (!candidates.some(fileExists)) {
    errors.push(`${dirKey}: listed file '${ref}' does not exist`);
  }
}

function checkListedDirectory(ref, dirKey, errors) {
  const candidates = [path.join(REPO_ROOT, dirKey, ref)];
  if (ref.includes("/")) {
    candidates.push(path.join(REPO_ROOT, ref));
  }
  const exists = candidates.some((candidate) => {
    return fs.existsSync(candidate) && fs.statSync(candidate).isDirectory();
  });
  if (!exists) {
    errors.push(`${dirKey}: listed directory '${ref}' does not exist`);
  }
}

function checkWildcardRef(token, dirKey, errors) {
  if (!token.includes(".")) return;

  if (token.includes("/")) {
    const slashIdx = token.lastIndexOf("/");
    const dirPart = token.slice(0, slashIdx);
    const pattern = token.slice(slashIdx + 1);
    const candidates = [path.join(REPO_ROOT, dirKey, dirPart), path.join(REPO_ROOT, dirPart)];
    const re = globToRegExp(pattern);
    const matched = candidates.some((dir) => {
      if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) return false;
      return fs.readdirSync(dir).some((name) => re.test(name));
    });
    if (!matched) {
      errors.push(`${dirKey}: listed wildcard '${token}' does not match any file`);
    }
    return;
  }

  const absDir = path.join(REPO_ROOT, dirKey);
  const re = globToRegExp(token);
  const matched =
    fs.existsSync(absDir) &&
    fs.statSync(absDir).isDirectory() &&
    fs.readdirSync(absDir).some((name) => re.test(name));
  if (!matched) {
    errors.push(`${dirKey}: listed wildcard '${token}' does not match any file`);
  }
}

function checkLayoutRefsInSection(dirKey, dirText, errors) {
  const absDir = path.join(REPO_ROOT, dirKey);
  if (!fs.existsSync(absDir) || !fs.statSync(absDir).isDirectory()) {
    errors.push(`SPEC.md Section 4 lists directory '${dirKey}' which does not exist`);
    return;
  }

  for (const segment of splitTopLevelCommas(dirText)) {
    for (const rawToken of segment.split(/\s+/)) {
      const token = cleanLayoutToken(rawToken);
      if (!token || !/^[A-Za-z0-9_./*{},+-]+$/.test(token)) continue;

      if (token.includes("*")) {
        checkWildcardRef(token, dirKey, errors);
        continue;
      }

      const braceMatch = token.match(/^([A-Za-z0-9_./+-]+)\.\{([^}]+)\}$/);
      if (braceMatch) {
        const prefix = braceMatch[1];
        const exts = braceMatch[2]
          .split(",")
          .map((ext) => ext.trim())
          .filter(Boolean);
        for (const ext of exts) {
          checkListedFile(`${prefix}.${ext}`, dirKey, errors);
        }
        continue;
      }

      const pairedMatch = token.match(/^([A-Za-z0-9_+.-]+)\.([A-Za-z0-9+]+)\/(\.[A-Za-z0-9+]+|[A-Za-z0-9+]+)$/);
      if (pairedMatch) {
        const stem = pairedMatch[1];
        const ext1 = pairedMatch[2];
        const ext2 = pairedMatch[3].replace(/^\./, "");
        if (
          KNOWN_FILE_EXTENSIONS.has(ext1.toLowerCase()) ||
          KNOWN_FILE_EXTENSIONS.has(ext2.toLowerCase())
        ) {
          checkListedFile(`${stem}.${ext1}`, dirKey, errors);
          checkListedFile(`${stem}.${ext2}`, dirKey, errors);
        }
        continue;
      }

      const extMatch = token.match(/\.([A-Za-z0-9]+)$/);
      if (extMatch && KNOWN_FILE_EXTENSIONS.has(extMatch[1].toLowerCase())) {
        checkListedFile(token, dirKey, errors);
        continue;
      }

      if (token.endsWith("/") && token.length > 1) {
        checkListedDirectory(token, dirKey, errors);
      }
    }
  }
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

test(`CMake MACSEEK_* options are documented in ${CMAKE_OPTIONS_DOC}`, () => {
  const cmakeText = fs.readFileSync(path.join(REPO_ROOT, "CMakeLists.txt"), "utf8");
  const options = extractCMakeOptions(cmakeText);

  assert.ok(options.includes("MACSEEK_BUILD_METAL"), "Expected MACSEEK_BUILD_METAL in CMakeLists.txt");
  assert.ok(options.includes("MACSEEK_REQUIRE_NODE_TESTS"), "Expected MACSEEK_REQUIRE_NODE_TESTS in CMakeLists.txt");
  assert.ok(
    options.includes("MACSEEK_REQUIRE_PLAYWRIGHT_TESTS"),
    "Expected MACSEEK_REQUIRE_PLAYWRIGHT_TESTS in CMakeLists.txt"
  );
  assert.ok(options.includes("MACSEEK_APPLE_MCPU"), "Expected MACSEEK_APPLE_MCPU in CMakeLists.txt");

  const content = fs.readFileSync(path.join(REPO_ROOT, CMAKE_OPTIONS_DOC), "utf8");
  const errors = [];
  for (const opt of options) {
    const re = new RegExp(`(?:^|[^A-Za-z0-9_]|-D)${opt}\\b`);
    if (!re.test(content)) {
      errors.push(`${CMAKE_OPTIONS_DOC}: missing CMake option '${opt}' (declared in CMakeLists.txt)`);
    }
  }

  assert.equal(errors.length, 0, `Undocumented CMake options found:\n  - ${errors.join("\n  - ")}`);
});

test("every file listed in SPEC.md Section 4 layout exists", () => {
  const specText = fs.readFileSync(path.join(REPO_ROOT, "SPEC.md"), "utf8");
  const dirSections = parseSpecLayoutBlock(specText);

  assert.ok(dirSections.size > 0, "Expected at least one directory section in SPEC.md Section 4 layout");

  const errors = [];
  for (const [dirKey, dirText] of dirSections) {
    checkLayoutRefsInSection(dirKey, dirText, errors);
  }

  assert.equal(
    errors.length,
    0,
    `SPEC.md Section 4 layout references missing files:\n  - ${errors.join("\n  - ")}`
  );
});
