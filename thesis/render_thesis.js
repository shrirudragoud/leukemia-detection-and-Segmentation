// Renders thesis/content.json into a Word document that follows Research_Paper_Template (A4; Times New Roman 12 pt;
// 1.5 spacing; justified; first line indented 1 cm; margins 3.5 cm left / 2.5 cm others; Roman then Arabic page numbers).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle, Footer,
  PageNumber, LineRuleType, TabStopType, LeaderType, NumberFormat, HeadingLevel, LevelFormat, VerticalAlign,
} = require("docx");

const HERE = __dirname;
const [, , inFile = path.join(HERE, "content.json"), outFile = path.join(HERE, "Thesis.docx")] = process.argv;
const doc = JSON.parse(fs.readFileSync(inFile, "utf8"));
const pagesFile = path.join(HERE, "pages.json");
const PAGES = fs.existsSync(pagesFile) ? JSON.parse(fs.readFileSync(pagesFile, "utf8")) : {};
const EQS = JSON.parse(fs.readFileSync(path.join(HERE, "eq", "sizes.json"), "utf8"));

const FONT = "Times New Roman";
const TW = 8505;                                   // text width: A4 21 cm - 3.5 cm - 2.5 cm, in twentieths of a point
const BODY = { line: 360, lineRule: LineRuleType.AUTO, after: 120 };
const SINGLE = { line: 240, lineRule: LineRuleType.AUTO };
const CAPT = { line: 276, lineRule: LineRuleType.AUTO };

// **bold**, *italic*, ^sup^, ~sub~
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const tok = m[0];
    if (tok.startsWith("**")) out.push(new TextRun({ text: tok.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (tok.startsWith("*")) out.push(new TextRun({ text: tok.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (tok.startsWith("^")) out.push(new TextRun({ text: tok.slice(1, -1), superScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: tok.slice(1, -1), subScript: true, font: FONT, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const GRID = { style: BorderStyle.SINGLE, size: 4, color: "000000" };

// ------------------------------------------------------------------ element builders
const body = (text, noindent) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: BODY, indent: { firstLine: noindent ? 0 : 567 }, children: runs(text) });
const centered = (text, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { ...BODY, ...(o.spacing || {}) }, children: runs(text, { bold: !!o.bold, size: o.size || 24 }) });
const blank = (n = 1) => Array.from({ length: n }, () => new Paragraph({ spacing: BODY, children: [] }));

function chapterHead(label, title) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, pageBreakBefore: true, spacing: { before: 0, after: 360, line: 276, lineRule: LineRuleType.AUTO },
    children: [new TextRun({ text: label, bold: true, size: 32, font: FONT }), new TextRun({ break: 1, text: title, bold: true, size: 32, font: FONT })] });
}
const unnumberedHead = (title) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, pageBreakBefore: true, spacing: { before: 0, after: 360 },
  children: [new TextRun({ text: title, bold: true, size: 32, font: FONT })] });
const secHead = (num, title) => new Paragraph({ heading: HeadingLevel.HEADING_2, keepNext: true, alignment: AlignmentType.LEFT, spacing: { before: 280, after: 120, line: 276, lineRule: LineRuleType.AUTO },
  children: [new TextRun({ text: `${num} ${title}`, bold: true, size: 28, font: FONT })] });
const subHead = (num, title) => new Paragraph({ heading: HeadingLevel.HEADING_3, keepNext: true, alignment: AlignmentType.LEFT, spacing: { before: 200, after: 100, line: 276, lineRule: LineRuleType.AUTO },
  children: [new TextRun({ text: `${num} ${title}`, bold: true, size: 24, font: FONT })] });

function figureBlock(b) {
  const f = path.isAbsolute(b.path) ? b.path : path.join(HERE, "..", b.path);
  const { w, h } = pngSize(f);
  let wpx = (b.width_cm / 2.54) * 96, hpx = (wpx * h) / w;
  const maxH = (17 / 2.54) * 96;
  if (hpx > maxH) { wpx = (wpx * maxH) / hpx; hpx = maxH; }
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80, ...SINGLE },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: Math.round(wpx), height: Math.round(hpx) },
        altText: { title: `Figure ${b.num}`, description: b.caption.replace(/[*^~]/g, "").slice(0, 240), name: `fig${b.num}` } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { ...CAPT, after: 240 }, keepLines: true,
      children: [new TextRun({ text: `Figure ${b.num} `, bold: true, font: FONT, size: 22 }), ...runs(b.caption, { size: 22 })] }),
  ];
}

function tableBlock(b) {
  const nc = b.header.length;
  const rel = b.widths || Array(nc).fill(1);
  const tot = rel.reduce((s, x) => s + x, 0);
  const widths = rel.map((x) => Math.round((x / tot) * TW));
  widths[nc - 1] += TW - widths.reduce((s, x) => s + x, 0);
  const al = (a) => (a === "right" ? AlignmentType.RIGHT : a === "center" ? AlignmentType.CENTER : AlignmentType.LEFT);
  const cell = (txt, i, bold) => new TableCell({ width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    borders: { top: GRID, bottom: GRID, left: GRID, right: GRID }, margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ alignment: bold ? AlignmentType.CENTER : al((b.align || [])[i]), spacing: SINGLE, children: runs(String(txt), { size: 20, bold }) })] });
  const rows = [new TableRow({ tableHeader: true, cantSplit: true, children: b.header.map((h, i) => cell(h, i, true)) }),
    ...b.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((v, i) => cell(v, i, false)) }))];
  const out = [new Paragraph({ spacing: { before: 120, after: 0, line: 120, lineRule: LineRuleType.EXACT }, keepNext: true, children: [] }),
    new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: widths, rows }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { ...CAPT, before: 100, after: b.foot ? 60 : 240 }, keepLines: true,
      children: [new TextRun({ text: `Table ${b.num}: `, bold: true, font: FONT, size: 22 }), ...runs(b.caption, { size: 22 })] })];
  if (b.foot) out.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { ...CAPT, after: 240 }, children: runs(b.foot, { size: 20 }) }));
  return out;
}

function equationBlock(b) {
  const file = path.join(HERE, "eq", `${b.key}.png`);
  const [pw, ph] = EQS[b.key];
  let w = pw / 3, h = ph / 3;                          // 3x device scale
  const maxW = 465;
  if (w > maxW) { h = (h * maxW) / w; w = maxW; }
  const cw = [567, TW - 567 - 850, 850];
  const mk = (children, i, al) => new TableCell({ width: { size: cw[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    borders: { top: NB, bottom: NB, left: NB, right: NB }, margins: { top: 40, bottom: 40, left: 0, right: 0 },
    children: [new Paragraph({ alignment: al, spacing: SINGLE, children })] });
  return [new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: cw, rows: [new TableRow({ cantSplit: true, children: [
    mk([], 0, AlignmentType.LEFT),
    mk([new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: Math.round(w), height: Math.round(h) },
      altText: { title: `Equation ${b.num}`, description: b.latex.slice(0, 240), name: `eq${b.num}` } })], 1, AlignmentType.CENTER),
    mk([new TextRun({ text: `(${b.num})`, font: FONT, size: 24 })], 2, AlignmentType.RIGHT)] })] }),
    new Paragraph({ spacing: { before: 0, after: 60, line: 120, lineRule: LineRuleType.EXACT }, children: [] })];
}

let listCount = 0;
const numbering = [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 794, hanging: 340 } } } }] }];
function listBlock(b) {
  let ref = "bul";
  if (b.ordered) {
    ref = `ol${listCount++}`;
    numbering.push({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 794, hanging: 397 } } } }] });
  }
  return b.items.map((t) => new Paragraph({ numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { ...BODY, after: 80 }, children: runs(t) }));
}

// ------------------------------------------------------------------ list pages
const dots = (text, page, o = {}) => new Paragraph({ spacing: { line: 276, lineRule: LineRuleType.AUTO, after: o.after ?? 60 }, indent: { left: o.left || 0, hanging: o.hanging || 0, right: 600 },
  tabStops: [{ type: TabStopType.RIGHT, position: TW, leader: LeaderType.DOT }],
  children: [...runs(text, { size: o.size || 24, bold: !!o.bold }), new TextRun({ text: "\t" + (page ?? ""), font: FONT, size: o.size || 24, bold: !!o.bold })] });

function contentsPage() {
  const out = [unnumberedHead("Contents")];
  for (const b of doc.body) {
    if (b.t === "chapter") out.push(dots(`${b.label}  ${b.title}`, PAGES[`ch:${b.n}`], { bold: true, after: 80 }));
    else if (b.t === "h0") out.push(dots(b.title, PAGES[`h0:${b.title}`], { bold: true, after: 80 }));
    else if (b.t === "sec" && b.num) out.push(dots(`${b.num}  ${b.title}`, PAGES[`sec:${b.num}`], { left: 567 + 567, hanging: 567 }));
    else if (b.t === "sub" && b.num) out.push(dots(`${b.num}  ${b.title}`, PAGES[`sub:${b.num}`], { left: 1134 + 794, hanging: 794, size: 22 }));
  }
  return out;
}
function figuresPage() {
  const out = [unnumberedHead("List of Figures")];
  for (const b of doc.body) if (b.t === "fig") out.push(dots(`Figure ${b.num}  ${b.caption.replace(/[*^~]/g, "").split(/(?<=\.)\s/)[0]}`, PAGES[`fig:${b.num}`], { left: 1134, hanging: 1134, size: 22 }));
  return out;
}
function tablesPage() {
  const out = [unnumberedHead("List of Tables")];
  for (const b of doc.body) if (b.t === "table") out.push(dots(`Table ${b.num}  ${b.caption.replace(/[*^~]/g, "").split(/(?<=\.)\s/)[0]}`, PAGES[`tab:${b.num}`], { left: 1134, hanging: 1134, size: 22 }));
  return out;
}
function abbreviationsPage() {
  const cw = [Math.round(TW * 0.25), TW - Math.round(TW * 0.25)];
  const mk = (t, i, bold) => new TableCell({ width: { size: cw[i], type: WidthType.DXA }, borders: { top: GRID, bottom: GRID, left: GRID, right: GRID }, margins: { top: 50, bottom: 50, left: 100, right: 100 },
    children: [new Paragraph({ spacing: SINGLE, children: runs(t, { size: 22, bold }) })] });
  const rows = [new TableRow({ tableHeader: true, children: [mk("Abbreviation", 0, true), mk("Full form", 1, true)] }),
    ...doc.abbreviations.map(([a, f]) => new TableRow({ cantSplit: true, children: [mk(a, 0, false), mk(f, 1, false)] }))];
  return [unnumberedHead("Abbreviations"), new Table({ width: { size: TW, type: WidthType.DXA }, columnWidths: cw, rows })];
}

// ------------------------------------------------------------------ front matter
const F = doc.front;
function titlePage() {
  return [...blank(2), centered(F.institution_line || "", { bold: true, size: 26 }), ...blank(3),
    centered(F.title, { bold: true, size: 34, spacing: { line: 360 } }), ...blank(3),
    centered(F.submission_line || "", { size: 24 }), ...blank(1),
    centered(`**${F.author}**`, { size: 28 }), ...blank(3),
    centered(F.dept_line || "", { size: 24 }), centered(F.month_year || "", { size: 24 })];
}
function declarationPage() {
  return [unnumberedHead("Declaration"), ...F.declaration.map((t) => body(t)), ...blank(2), new Paragraph({ spacing: BODY, children: runs(F.declaration_sign) })];
}
function certificatePage() {
  return [unnumberedHead("Supervisor’s Certificate"), ...F.certificate.map((t) => body(t)), ...blank(2), new Paragraph({ spacing: BODY, children: runs(F.certificate_sign) })];
}
function abstractPage() {
  return [unnumberedHead("Abstract"), ...F.abstract.map((t) => body(t)), new Paragraph({ spacing: { ...BODY, before: 240 }, children: runs(`**Keywords:** ${F.keywords}`) })];
}
function ackPage() { return [unnumberedHead("Acknowledgements"), ...F.acknowledgements.map((t) => body(t))]; }

// ------------------------------------------------------------------ main body
function bodyChildren() {
  const out = [];
  for (const b of doc.body) {
    switch (b.t) {
      case "chapter": out.push(chapterHead(b.label, b.title)); break;
      case "h0": out.push(unnumberedHead(b.title)); break;
      case "sec": out.push(secHead(b.num || "", b.title)); break;
      case "sub": out.push(subHead(b.num || "", b.title)); break;
      case "p": out.push(body(b.text, b.noindent)); break;
      case "list": out.push(...listBlock(b)); break;
      case "eq": out.push(...equationBlock(b)); break;
      case "fig": out.push(...figureBlock(b)); break;
      case "table": out.push(...tableBlock(b)); break;
      case "refs":
        for (const r of doc.references)
          out.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 276, lineRule: LineRuleType.AUTO, after: 100 }, indent: { left: 567, hanging: 567 }, children: runs(`[${r.n}]\t${r.text}`, { size: 22 }) }));
        break;
      default: throw new Error("unknown block " + b.t);
    }
  }
  return out;
}

const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] });
const page = (fmt, start) => ({ size: { width: 11906, height: 16838 }, margin: { top: 1417, bottom: 1417, left: 1984, right: 1417 }, pageNumbers: { start, formatType: fmt } });
const H = (id, name, lvl, size, before, after) => ({ id, name, basedOn: "Normal", next: "Normal", quickFormat: true,
  run: { font: FONT, size, bold: true, color: "000000" }, paragraph: { spacing: { before, after }, outlineLevel: lvl } });

const bodyKids = bodyChildren();
const doc2 = new Document({
  creator: F.author, title: F.title,
  styles: { default: { document: { run: { font: FONT, size: 24, color: "000000" } } },
    paragraphStyles: [H("Heading1", "Heading 1", 0, 32, 0, 360), H("Heading2", "Heading 2", 1, 28, 280, 120), H("Heading3", "Heading 3", 2, 24, 200, 100)] },
  numbering: { config: numbering },
  sections: [
    { properties: { page: page(NumberFormat.LOWER_ROMAN, 1) }, children: titlePage() },
    { properties: { page: page(NumberFormat.LOWER_ROMAN, 2) }, footers: { default: footer },
      children: [...declarationPage(), ...certificatePage(), ...abstractPage(), ...ackPage(), ...contentsPage(), ...figuresPage(), ...tablesPage(), ...abbreviationsPage()] },
    { properties: { page: page(NumberFormat.DECIMAL, 1) }, footers: { default: footer }, children: bodyKids },
  ],
});
Packer.toBuffer(doc2).then((buf) => { fs.writeFileSync(outFile, buf); console.log("wrote", outFile, buf.length, "bytes"); });
