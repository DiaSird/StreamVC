// YAML editor on top of a plain <textarea> (no libraries):
//   - syntax highlighting (a coloured <pre> drawn behind the transparent text)
//   - completion of keys and values: Ctrl+Space, or automatically while typing
//   - formatting: Shift+Alt+F (done by the server, see web_ui/config_assist.py)
//   - Enter keeps the indentation, Tab / Shift+Tab indent / outdent
// The completion data comes from the LightningCLI of train.py (/api/config/schema).
"use strict";

const YamlEditor = (() => {
  // ------------------------------------------------------------ parsing
  const KEY_RE = /^("(?:[^"\\]|\\.)*"|'[^']*'|[^\s#"'][^#]*?)([ \t]*:)(?=[ \t]|$)/;
  const BLOCK_RE = /^[|>][+-]?\d*$/;

  /** Split "value  # comment" (a # inside quotes is not a comment). */
  function splitComment(text) {
    let quote = null;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (quote) {
        if (c === "\\" && quote === '"') i++;
        else if (c === quote) quote = null;
      } else if (c === '"' || c === "'") {
        if (i === 0 || /[\s\[{,:]/.test(text[i - 1])) quote = c;
      } else if (c === "#" && (i === 0 || /\s/.test(text[i - 1]))) {
        return [text.slice(0, i), text.slice(i)];
      }
    }
    return [text, ""];
  }

  /** One line -> {indent, dashCols, key, keyCol, valueFrom, valueTo, value, comment, blank, isComment}. */
  function parseLine(line) {
    const indent = line.length - line.trimStart().length;
    const info = { indent, dashCols: [], key: null, keyCol: indent, blank: !line.trim(), isComment: false };
    if (info.blank) return info;
    let pos = indent;
    if (line[pos] === "#") return { ...info, isComment: true, comment: line.slice(pos) };
    let m;
    while ((m = /^-(?:[ \t]+|$)/.exec(line.slice(pos)))) {
      info.dashCols.push(pos);
      pos += m[0].length;
    }
    info.keyCol = pos;
    const rest = line.slice(pos);
    const key = KEY_RE.exec(rest);
    let valueFrom = pos;
    if (key && !/^[\[{]/.test(rest)) {
      info.key = key[1].replace(/^(["'])(.*)\1$/, "$2");
      valueFrom = pos + key[0].length;
      while (line[valueFrom] === " " || line[valueFrom] === "\t") valueFrom++;
    }
    const [value, comment] = splitComment(line.slice(valueFrom));
    info.value = value.trimEnd();
    info.valueFrom = valueFrom;
    info.valueTo = valueFrom + info.value.length;
    info.comment = comment;
    return info;
  }

  /** Walk lines [0, end) and track the key path of every line.
   *  Stack entries: {col, seg, id, line}; seg "[]" marks a list item. */
  function walk(lines, end = lines.length) {
    const stack = [];
    const infos = [];
    let block = null; // indent that block scalar content must exceed
    for (let i = 0; i < end; i++) {
      const line = lines[i];
      const indent = line.length - line.trimStart().length;
      if (block !== null && (!line.trim() || indent > block)) { infos.push(null); continue; }
      block = null;
      const info = parseLine(line);
      if (info.blank || info.isComment) { infos.push(null); continue; }
      for (const d of info.dashCols) {
        while (stack.length && (stack.at(-1).col > d || (stack.at(-1).col === d && stack.at(-1).seg === "[]"))) stack.pop();
        stack.push({ col: d, seg: "[]", id: `${i}:${d}`, line: i });
      }
      if (info.key !== null) {
        while (stack.length && stack.at(-1).col >= info.keyCol) stack.pop();
        info.path = stack.map((e) => e.seg);
        info.parentId = stack.at(-1)?.id ?? "root";
        stack.push({ col: info.keyCol, seg: info.key, id: `${i}:${info.keyCol}`, line: i });
      }
      if (BLOCK_RE.test(info.value || "")) block = info.dashCols.length && info.key === null ? info.dashCols.at(-1) : info.keyCol;
      infos.push(info);
    }
    return { stack, infos };
  }

  const pathString = (segs) => segs.reduce((s, seg) => (seg === "[]" ? s + "[]" : s ? `${s}.${seg}` : seg), "");

  /** What is being typed at (row, col): a key, a value, or nothing. */
  function contextAt(lines, row, col) {
    const line = lines[row];
    const before = line.slice(0, col);
    if (splitComment(before)[1]) return null;
    const { stack } = walk(lines, row);
    const st = stack.slice();
    const keyMatch = /^(\s*)((?:-[ \t]+)*)([\w.\/-]*)$/.exec(before);
    const applyDashes = (indent, dashText) => {
      let pos = indent;
      for (const d of dashText.match(/-[ \t]+/g) || []) {
        while (st.length && (st.at(-1).col > pos || (st.at(-1).col === pos && st.at(-1).seg === "[]"))) st.pop();
        st.push({ col: pos, seg: "[]", id: `${row}:${pos}`, line: row });
        pos += d.length;
      }
      return pos;
    };
    if (keyMatch) {
      const keyCol = applyDashes(keyMatch[1].length, keyMatch[2]);
      while (st.length && st.at(-1).col >= keyCol) st.pop();
      const tail = /^[\w.\/-]*/.exec(line.slice(col))[0];
      return {
        mode: "key", segs: st.map((e) => e.seg), stack: st, parentId: st.at(-1)?.id ?? "root",
        partial: keyMatch[3], from: col - keyMatch[3].length, to: col + tail.length, keyCol,
        hasColon: /^[\w.\/-]*[ \t]*:/.test(line.slice(col)),
      };
    }
    const valueMatch = /^(\s*)((?:-[ \t]+)*)("(?:[^"\\]|\\.)*"|'[^']*'|[^\s#"'][^:#]*?)[ \t]*:[ \t]+([^#]*)$/.exec(before);
    if (valueMatch) {
      const keyCol = applyDashes(valueMatch[1].length, valueMatch[2]);
      while (st.length && st.at(-1).col >= keyCol) st.pop();
      const key = valueMatch[3].replace(/^(["'])(.*)\1$/, "$2");
      const info = parseLine(line);
      return {
        mode: "value", segs: [...st.map((e) => e.seg), key], stack: st, key,
        // Replace up to the end of the value, never the spaces before a comment.
        partial: valueMatch[4], from: col - valueMatch[4].length, to: info.value ? Math.max(col, info.valueTo) : col, keyCol,
      };
    }
    return null;
  }

  // ------------------------------------------------------- highlighting
  const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  const tok = (cls, s) => (s ? `<span class="y-${cls}">${esc(s)}</span>` : "");

  function scalarClass(s) {
    if (/^(true|false|True|False|TRUE|FALSE|null|Null|NULL|~|yes|no|on|off)$/.test(s)) return "bool";
    if (/^[-+]?(\d[\d_]*(\.\d*)?|\.\d+)([eE][-+]?\d+)?$|^0x[\da-fA-F]+$|^[-+]?\.(inf|Inf)$|^\.nan$/.test(s)) return "num";
    if (BLOCK_RE.test(s)) return "punct";
    if (/^[&*!]/.test(s)) return "anchor";
    return "str";
  }

  function highlightValue(value) {
    if (!value) return "";
    if (!/^[\[{]/.test(value)) {
      const core = value.trim();
      const lead = value.slice(0, value.indexOf(core));
      return esc(lead) + tok(/^["']/.test(core) ? "str" : scalarClass(core), core) + esc(value.slice(lead.length + core.length));
    }
    // Flow collection: [a, b] / {k: v}
    return value.replace(/("(?:[^"\\]|\\.)*"|'[^']*')|([\[\]{},:])|([^\[\]{},:"']+)/g, (m, str, punct, word) => {
      if (str) return tok("str", str);
      if (punct) return tok("punct", punct);
      const core = word.trim();
      if (!core) return esc(word);
      const i = word.indexOf(core);
      return esc(word.slice(0, i)) + tok(scalarClass(core), core) + esc(word.slice(i + core.length));
    });
  }

  function highlight(text) {
    const out = [];
    let block = null;
    for (const line of text.split(/\r?\n/)) {
      const indent = line.length - line.trimStart().length;
      if (block !== null && (!line.trim() || indent > block)) { out.push(tok("str", line)); continue; }
      block = null;
      const info = parseLine(line);
      if (info.blank) { out.push(esc(line)); continue; }
      if (info.isComment) { out.push(esc(line.slice(0, indent)) + tok("comment", info.comment)); continue; }
      if (/^(---|\.\.\.)\s*$/.test(line)) { out.push(tok("punct", line)); continue; }
      let html = esc(line.slice(0, indent));
      let pos = indent;
      for (const d of info.dashCols) {
        const next = info.dashCols.find((c) => c > d) ?? info.keyCol;
        html += tok("punct", "-") + esc(line.slice(d + 1, next));
        pos = next;
      }
      if (info.key !== null) {
        const keyText = line.slice(pos, info.valueFrom).replace(/[ \t]*$/, "");
        const colon = keyText.lastIndexOf(":");
        html += tok("key", keyText.slice(0, colon)) + tok("punct", ":") + esc(line.slice(pos + colon + 1, info.valueFrom));
      } else {
        html += esc(line.slice(pos, info.valueFrom));
      }
      html += highlightValue(line.slice(info.valueFrom, info.valueFrom + info.value.length));
      html += esc(line.slice(info.valueTo, line.length - info.comment.length));
      html += tok("comment", info.comment);
      out.push(html);
      if (BLOCK_RE.test(info.value)) block = info.key === null && info.dashCols.length ? info.dashCols.at(-1) : info.keyCol;
    }
    return out.join("\n");
  }

  // ------------------------------------------------- value get / set
  function findKeyLine(lines, segs) {
    const { infos } = walk(lines);
    const want = segs.join(".");
    return infos.findIndex((info) => info && info.key !== null && !info.path.includes("[]") && [...info.path, info.key].join(".") === want);
  }

  function unquote(v) {
    if (/^"(.*)"$/.test(v)) { try { return JSON.parse(v); } catch { return v.slice(1, -1); } }
    if (/^'(.*)'$/.test(v)) return v.slice(1, -1).replace(/''/g, "'");
    return v;
  }

  /** Plain value of a top-level-ish key such as ["data", "train_dir"]; "" for null/missing. */
  function getValue(text, segs) {
    const lines = text.split(/\r?\n/);
    const row = findKeyLine(lines, segs);
    if (row < 0) return "";
    const value = parseLine(lines[row]).value.trim();
    return /^(null|Null|NULL|~|)$/.test(value) ? "" : unquote(value);
  }

  /** Quote a string for YAML only when needed. "" -> null. */
  function quote(s) {
    if (s === "" || s == null) return "null";
    if (/^[\w./\\-][\w ./\\:()-]*$/.test(s) && !/(:\s|:$|\s$)/.test(s) && scalarClass(s) === "str") return s;
    return JSON.stringify(s);
  }

  /** Text with key `segs` set to the YAML scalar `yamlValue` (comments are kept). */
  function setValue(text, segs, yamlValue) {
    const lines = text.split(/\r?\n/); // the textarea itself always uses "\n"
    const row = findKeyLine(lines, segs);
    if (row >= 0) {
      const info = parseLine(lines[row]);
      const line = lines[row];
      const sep = /[ \t]$/.test(line.slice(0, info.valueFrom)) ? "" : " ";
      const post = info.comment && !info.value ? " " : ""; // keep "# comment" a comment
      lines[row] = line.slice(0, info.valueFrom) + sep + yamlValue + post + line.slice(info.valueTo);
      return lines.join("\n");
    }
    // Missing key: insert it at the end of its parent block.
    const parent = segs.slice(0, -1);
    const parentRow = parent.length ? findKeyLine(lines, parent) : -1;
    if (parent.length && parentRow < 0) {
      if (parent.length > 1) return setValue(setValue(text, parent, ""), segs, yamlValue);
      const sep = !text || text.endsWith("\n") ? "" : "\n";
      return `${text}${sep}${parent[0]}:\n  ${segs.at(-1)}: ${yamlValue}\n`;
    }
    const { infos } = walk(lines);
    const parentInfo = parentRow >= 0 ? infos[parentRow] : null;
    const parentCol = parentInfo ? parentInfo.keyCol : -1;
    const parentId = parentInfo ? `${parentRow}:${parentCol}` : "root";
    let childCol = parentCol + 2;
    let last = parentRow;
    for (let i = parentRow + 1; i < lines.length; i++) {
      const info = infos[i];
      if (info === null) {
        const s = lines[i].trim();
        if (s && !s.startsWith("#")) last = i; // block scalar content
        continue;
      }
      if ((info.dashCols[0] ?? info.keyCol) <= parentCol) break;
      last = i;
      if (info.parentId === parentId) childCol = info.keyCol;
    }
    if (parentInfo && /^(null|~)$/.test(parentInfo.value.trim())) {
      lines[parentRow] = lines[parentRow].slice(0, parentInfo.valueFrom).trimEnd() + lines[parentRow].slice(parentInfo.valueTo);
    }
    lines.splice(last + 1, 0, `${" ".repeat(Math.max(0, childCol))}${segs.at(-1)}: ${yamlValue}`);
    return lines.join("\n");
  }

  // ------------------------------------------------ list get / set
  /** Rows of a block list ("- item") directly under the key on line `row`. */
  function blockListRows(lines, row) {
    const keyIndent = parseLine(lines[row]).indent;
    const rows = [];
    for (let i = row + 1; i < lines.length; i++) {
      const info = parseLine(lines[i]);
      if (info.blank || info.isComment) continue;
      if (info.indent < keyIndent || (info.indent === keyIndent && !info.dashCols.length)) break;
      if (!info.dashCols.length) break;
      rows.push(i);
    }
    return rows;
  }

  /** Items of "[a, 'b, c', \"d\"]" (no nesting). */
  function parseFlowList(v) {
    const body = v.trim().replace(/^\[/, "").replace(/\]$/, "");
    const items = [];
    let cur = "", q = null;
    for (let i = 0; i < body.length; i++) {
      const c = body[i];
      if (q) {
        cur += c;
        if (c === "\\" && q === '"') { cur += body[++i] ?? ""; continue; }
        if (c === q) q = null;
      } else if (c === '"' || c === "'") { q = c; cur += c; }
      else if (c === ",") { items.push(cur.trim()); cur = ""; }
      else cur += c;
    }
    if (cur.trim()) items.push(cur.trim());
    return items.filter((x) => x !== "").map(unquote);
  }

  /** A key that may hold one string, a flow list [a, b] or a block list. */
  function getList(text, segs) {
    const lines = text.split(/\r?\n/);
    const row = findKeyLine(lines, segs);
    if (row < 0) return [];
    const value = parseLine(lines[row]).value.trim();
    if (value.startsWith("[")) return parseFlowList(value);
    if (!/^(null|Null|NULL|~|)$/.test(value)) return [unquote(value)];
    return blockListRows(lines, row).map((i) => {
      const info = parseLine(lines[i]);
      return unquote(lines[i].slice(info.keyCol).replace(/\s+#.*$/, "").trim());
    }).filter((x) => x !== "");
  }

  /** Text with key `segs` set to a list: null, one plain value, or a flow list. */
  function setList(text, segs, items) {
    items = items.map((x) => x.trim()).filter(Boolean);
    let lines = text.split(/\r?\n/);
    const row = findKeyLine(lines, segs);
    if (row >= 0) {
      const drop = new Set(blockListRows(lines, row));
      if (drop.size) lines = lines.filter((_, i) => !drop.has(i));
    }
    const flowItem = (x) => (/[,[\]{}#&*!|>%@`]/.test(x) ? JSON.stringify(x) : quote(x));
    const yaml = items.length === 0 ? "null"
      : items.length === 1 ? quote(items[0])
        : `[${items.map(flowItem).join(", ")}]`;
    return setValue(lines.join("\n"), segs, yaml);
  }

  // ----------------------------------------------------------- editor
  class Editor {
    /**
     * @param {HTMLTextAreaElement} textarea  inside a .code-editor wrapper
     * @param {object} opts {loadSchema(), loadClass(path), format(text), onError(msg), t}
     */
    constructor(textarea, opts) {
      this.el = textarea;
      this.opts = opts;
      this.wrap = textarea.parentElement;
      this.pre = this.wrap.querySelector(".code-highlight");
      this.code = this.pre.querySelector("code");
      this.popup = this.wrap.querySelector(".completion");
      this.list = this.popup.querySelector("ul");
      this.docEl = this.popup.querySelector(".completion-doc");
      this.items = [];
      this.active = 0;
      this.ctx = null;
      this.schema = null;
      this.classes = new Map(); // class_path -> {args} | Promise
      this.measure = document.createElement("canvas").getContext("2d");

      textarea.addEventListener("input", (e) => this.onInput(e));
      textarea.addEventListener("scroll", () => this.syncScroll());
      textarea.addEventListener("keydown", (e) => this.onKeyDown(e));
      textarea.addEventListener("blur", () => setTimeout(() => this.close(), 150));
      textarea.addEventListener("click", () => this.close());
      this.list.addEventListener("mousedown", (e) => {
        const li = e.target.closest("li[data-i]");
        if (!li) return;
        e.preventDefault(); // keep the focus in the textarea
        this.active = Number(li.dataset.i);
        this.accept();
      });
      new ResizeObserver(() => this.syncScroll()).observe(textarea);
      this.refresh();
    }

    // --- rendering
    refresh() {
      this.code.innerHTML = highlight(this.el.value) + "\n";
      this.syncScroll();
    }

    syncScroll() {
      this.pre.style.transform = `translate(${-this.el.scrollLeft}px, ${-this.el.scrollTop}px)`;
      if (!this.popup.hidden) this.place();
    }

    // --- text edits that keep the browser's undo history
    replace(from, to, text) {
      const el = this.el;
      el.focus();
      el.setSelectionRange(from, to);
      this.applying = true;
      const ok = document.execCommand && document.execCommand("insertText", false, text);
      if (!ok) {
        el.setRangeText(text, from, to, "end");
        el.dispatchEvent(new Event("input", { bubbles: true }));
      }
      this.applying = false;
      this.refresh();
    }

    setText(text) {
      this.el.value = text;
      this.close();
      this.refresh();
    }

    /** Replace the whole text as one undo step (used by formatting / setValue). */
    replaceAll(text) {
      const { selectionStart } = this.el;
      const row = this.el.value.slice(0, selectionStart).split("\n").length - 1;
      this.replace(0, this.el.value.length, text);
      const lines = text.split("\n");
      const pos = lines.slice(0, Math.min(row, lines.length - 1)).join("\n").length + (row ? 1 : 0);
      this.el.setSelectionRange(pos, pos);
    }

    cursor() {
      const pos = this.el.selectionStart;
      const before = this.el.value.slice(0, pos);
      const row = before.split("\n").length - 1;
      const lineStart = before.lastIndexOf("\n") + 1;
      return { pos, row, col: pos - lineStart, lineStart, lines: this.el.value.split("\n") };
    }

    // --- events
    onInput(e) {
      this.refresh();
      this.opts.onChange?.();
      if (this.applying) return;
      const typed = e.inputType === "insertText" && /^[\w.\/-]$/.test(e.data || "");
      if (!this.popup.hidden) this.open(false);
      else if (typed) this.open(false, true);
    }

    onKeyDown(e) {
      const open = !this.popup.hidden;
      if ((e.ctrlKey || e.metaKey) && (e.code === "Space" || e.key === ".")) {
        e.preventDefault();
        this.open(true);
        return;
      }
      if (e.shiftKey && e.altKey && e.code === "KeyF") {
        e.preventDefault();
        this.format();
        return;
      }
      if (open) {
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          this.move(e.key === "ArrowDown" ? 1 : -1);
          return;
        }
        if (e.key === "PageDown" || e.key === "PageUp") {
          e.preventDefault();
          this.move(e.key === "PageDown" ? 8 : -8);
          return;
        }
        if ((e.key === "Enter" || e.key === "Tab") && this.items.length) {
          e.preventDefault();
          this.accept();
          return;
        }
        if (e.key === "Escape") {
          e.preventDefault();
          this.close();
          return;
        }
        if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) this.close();
      }
      if (e.key === "Tab" && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        e.shiftKey ? this.outdent() : this.replace(this.el.selectionStart, this.el.selectionEnd, "  ");
        return;
      }
      if (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.isComposing) {
        e.preventDefault();
        this.newline();
      }
    }

    newline() {
      const { pos, row, lines, col } = this.cursor();
      const line = lines[row];
      const before = line.slice(0, col);
      const info = parseLine(line);
      let indent = info.blank ? before.length : info.key !== null ? info.keyCol : info.indent;
      if (/:\s*$/.test(splitComment(before)[0])) indent = (info.key !== null ? info.keyCol : info.indent) + 2;
      this.replace(pos, this.el.selectionEnd, "\n" + " ".repeat(indent));
    }

    outdent() {
      const { row, lines, lineStart, pos } = this.cursor();
      const n = Math.min(2, lines[row].length - lines[row].trimStart().length);
      if (!n) return;
      this.replace(lineStart, lineStart + n, "");
      const p = Math.max(lineStart, pos - n);
      this.el.setSelectionRange(p, p);
    }

    async format() {
      try {
        const text = await this.opts.format(this.el.value);
        if (text !== this.el.value) this.replaceAll(text);
        this.opts.onFormatted?.();
      } catch (err) {
        this.opts.onError?.(err.message);
      }
    }

    // --- completion data
    async ensureSchema() {
      if (this.schema) return this.schema;
      if (!this.schemaPromise) {
        this.schemaPromise = this.opts.loadSchema().then((s) => (this.schema = s.keys))
          .catch((err) => { this.schemaPromise = null; throw err; });
      }
      return this.schemaPromise;
    }

    classArgs(classPath) {
      const hit = this.classes.get(classPath);
      if (hit && !(hit instanceof Promise)) return hit;
      if (!hit) {
        const p = this.opts.loadClass(classPath)
          .then((data) => { this.classes.set(classPath, data.args); if (!this.popup.hidden) this.open(this.forced); })
          .catch(() => this.classes.set(classPath, {}));
        this.classes.set(classPath, p);
      }
      return null; // still loading
    }

    /** class_path written next to the "init_args" key of stack entry `entry`. */
    classPathOf(entry, lines) {
      const { infos } = walk(lines);
      const owner = infos[entry.line];
      if (!owner) return null;
      const sibling = infos.find((info) => info && info.parentId === owner.parentId && info.key === "class_path");
      return sibling ? unquote(sibling.value.trim()) : null;
    }

    /** Schema entry for "a.b[]" style paths; {classItem} for class_path/init_args mappings. */
    lookup(path) {
      const s = this.schema;
      if (s[path]) return s[path];
      if (path.endsWith("[]") && s[path.slice(0, -2)]?.classes) return { classItem: true };
      return null;
    }

    candidates(ctx, lines) {
      const s = this.schema;
      const path = pathString(ctx.segs);
      const out = [];
      const add = (label, info = {}, kind = "key") => out.push({ label, info, kind });
      if (ctx.mode === "key") {
        const parent = path;
        const entry = parent ? this.lookup(parent) : null;
        if (!parent) {
          Object.keys(s).filter((k) => !k.includes(".")).forEach((k) => add(k, s[k]));
        } else if (parent.endsWith(".init_args") || parent === "init_args") {
          const ownerEntry = ctx.stack.at(-1);
          const cls = this.classPathOf(ownerEntry, lines);
          if (cls) {
            const args = this.classArgs(cls);
            if (!args) return null;
            Object.entries(args).forEach(([k, v]) => add(k, v));
          }
        } else if (entry?.classItem || (entry?.classes && !entry.section)) {
          add("class_path", { type: "str", doc: entry.doc }, "key");
          add("init_args", { section: true }, "key");
        } else if (entry?.section) {
          Object.keys(s).filter((k) => k.startsWith(parent + ".") && !k.slice(parent.length + 1).includes("."))
            .forEach((k) => add(k.slice(parent.length + 1), s[k]));
        }
        // Hide keys already present in the same mapping.
        const { infos } = walk(lines);
        const used = new Set(infos.filter((info, i) => info && info.parentId === ctx.parentId && i !== this.cursor().row).map((info) => info.key));
        return out.filter((c) => !used.has(c.label));
      }
      // value mode
      if (ctx.key === "class_path") {
        const owner = pathString(ctx.segs.slice(0, -1)).replace(/\[\]$/, "");
        (s[owner]?.classes || []).forEach((c) => add(c, { type: "class" }, "class"));
        return out;
      }
      const ownerSegs = ctx.segs.slice(0, -1);
      if (ownerSegs.at(-1) === "init_args") {
        const cls = this.classPathOf(ctx.stack.at(-1), lines);
        if (cls) {
          const args = this.classArgs(cls);
          if (!args) return null;
          (args[ctx.key]?.values || []).forEach((v) => add(v, args[ctx.key], "value"));
        }
        return out;
      }
      const entry = s[path];
      (entry?.values || []).forEach((v) => add(v, entry, "value"));
      (entry?.classes || []).forEach((c) => add(c, { type: "class" }, "class"));
      return out;
    }

    // --- popup
    async open(forced, auto = false) {
      this.forced = forced;
      const { row, col, lines } = this.cursor();
      const ctx = contextAt(lines, row, col);
      if (!ctx || (auto && !ctx.partial)) return this.close();
      this.ctx = ctx;
      if (!this.schema) {
        if (!forced && !auto) return this.close();
        this.show([{ label: this.opts.t("comp.loading"), disabled: true }]);
        try { await this.ensureSchema(); } catch (err) { this.opts.onError?.(err.message); return this.close(); }
        return this.open(forced, auto);
      }
      let items = this.candidates(ctx, lines);
      if (items === null) return this.show([{ label: this.opts.t("comp.loading"), disabled: true }]);
      const p = ctx.partial.trim().toLowerCase();
      const starts = items.filter((c) => c.label.toLowerCase().startsWith(p));
      const contains = items.filter((c) => !c.label.toLowerCase().startsWith(p) && c.label.toLowerCase().includes(p)
        || (c.kind === "class" && p && c.label.toLowerCase().split(".").pop().startsWith(p) && !c.label.toLowerCase().startsWith(p)));
      items = [...new Map([...starts, ...contains].map((c) => [c.label, c])).values()];
      if (!items.length || (!forced && items.length === 1 && items[0].label === ctx.partial.trim())) {
        return forced ? this.show([{ label: this.opts.t("comp.none"), disabled: true }]) : this.close();
      }
      this.show(items);
    }

    show(items) {
      this.items = items.filter((c) => !c.disabled);
      this.active = Math.min(this.active, Math.max(0, this.items.length - 1));
      if (!this.popup.hidden && this.lastLabels !== items.map((c) => c.label).join("\n")) this.active = 0;
      this.lastLabels = items.map((c) => c.label).join("\n");
      const icon = { key: "K", value: "V", class: "C" };
      this.list.innerHTML = items.map((c, i) => c.disabled
        ? `<li class="muted">${esc(c.label)}</li>`
        : `<li data-i="${i}" class="${i === this.active ? "active" : ""}"><i class="c-${c.kind}">${icon[c.kind]}</i>`
        + `<span>${esc(c.label)}</span><small>${esc(c.info?.section ? "{…}" : c.info?.type || "")}</small></li>`).join("");
      this.popup.hidden = false;
      this.renderDoc();
      this.place();
    }

    renderDoc() {
      const c = this.items[this.active];
      const info = c?.info || {};
      const parts = [];
      if (info.required) parts.push(`<b>${esc(this.opts.t("comp.required"))}</b>`);
      if (info.default !== undefined && c.kind === "key") parts.push(`<b>${esc(this.opts.t("comp.default", { v: info.default }))}</b>`);
      if (info.doc) parts.push(esc(info.doc.length > 400 ? info.doc.slice(0, 400) + "…" : info.doc));
      this.docEl.innerHTML = parts.join("<br>");
      this.docEl.hidden = !parts.length;
      this.list.querySelector("li.active")?.scrollIntoView({ block: "nearest" });
    }

    move(delta) {
      if (!this.items.length) return;
      this.active = (this.active + delta + this.items.length) % this.items.length;
      this.list.querySelectorAll("li[data-i]").forEach((li) => li.classList.toggle("active", Number(li.dataset.i) === this.active));
      this.renderDoc();
    }

    place() {
      const el = this.el;
      const { row, col, lines } = this.cursor();
      const cs = getComputedStyle(el);
      this.measure.font = `${cs.fontSize} ${cs.fontFamily}`;
      const lineHeight = parseFloat(cs.lineHeight);
      const startCol = this.ctx ? this.ctx.from : col;
      const x = parseFloat(cs.paddingLeft) + this.measure.measureText(lines[row].slice(0, startCol)).width - el.scrollLeft;
      const y = parseFloat(cs.paddingTop) + (row + 1) * lineHeight - el.scrollTop;
      const maxX = this.wrap.clientWidth - this.popup.offsetWidth - 4;
      this.popup.style.left = `${Math.max(4, Math.min(x, maxX))}px`;
      // Below the cursor line, or above it when there is more room there;
      // shrink the popup so it never covers the line being edited.
      const spaceBelow = this.wrap.clientHeight - y - 4;
      const spaceAbove = y - lineHeight - 4;
      const below = spaceBelow >= Math.min(this.popup.scrollHeight, 200) || spaceBelow >= spaceAbove;
      this.popup.style.maxHeight = `${Math.max(60, below ? spaceBelow : spaceAbove)}px`;
      const h = this.popup.offsetHeight;
      this.popup.style.top = `${below ? y + 2 : Math.max(0, y - lineHeight - h - 2)}px`;
    }

    close() {
      this.popup.hidden = true;
      this.items = [];
      this.active = 0;
    }

    accept() {
      const item = this.items[this.active];
      const ctx = this.ctx;
      if (!item || !ctx) return;
      const { lineStart } = this.cursor();
      const from = lineStart + ctx.from;
      const to = lineStart + ctx.to;
      this.close();
      if (ctx.mode === "value") {
        const next = this.el.value[to];
        this.replace(from, to, item.label + (next === "#" ? " " : ""));
        if (next === "#") this.el.setSelectionRange(from + item.label.length, from + item.label.length);
        return;
      }
      const pad = (n) => " ".repeat(n);
      const info = item.info || {};
      const isList = /^list\[|^List\[/.test(info.type || "") || /\| list\[/.test(info.type || "");
      let text = item.label;
      let reopen = false;
      if (!ctx.hasColon) {
        if (info.classes && isList) { text += `:\n${pad(ctx.keyCol + 2)}- class_path: `; reopen = true; }
        else if (info.classes && !info.values?.length) { text += `:\n${pad(ctx.keyCol + 2)}class_path: `; reopen = true; }
        else if (info.section) { text += `:\n${pad(ctx.keyCol + 2)}`; reopen = true; }
        else { text += ": "; reopen = (info.values || []).length > 0 || item.label === "class_path"; }
      }
      this.replace(from, to, text);
      if (reopen) setTimeout(() => this.open(true), 0);
    }
  }

  return { attach: (textarea, opts) => new Editor(textarea, opts), getValue, setValue, getList, setList, quote, highlight, contextAt, walk };
})();
