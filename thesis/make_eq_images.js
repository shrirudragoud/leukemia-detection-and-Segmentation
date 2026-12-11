// Render every equation in thesis/eq_list.json to a tight transparent PNG (KaTeX + headless Chromium).
const fs = require("fs"), path = require("path"), { execFileSync } = require("child_process");
const katex = require("katex");
const D = __dirname, CHROME = process.env.CHROME || "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome";
const list = JSON.parse(fs.readFileSync(path.join(D, "eq_list.json"), "utf8"));
const work = path.join(D, "_work"); fs.mkdirSync(work, { recursive: true }); fs.mkdirSync(path.join(D, "eq"), { recursive: true });
const css = "file://" + path.join(D, "node_modules/katex/dist/katex.min.css");
for (const e of list) {
  const html = `<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="${css}"><style>html,body{margin:0;background:transparent}
  #m{display:inline-block;padding:10px 14px;font-size:16px}.katex{font-size:1em}</style><body><div id="m">${katex.renderToString(e.latex, { displayMode: true, throwOnError: true, trust: false })}</div>`;
  const hp = path.join(work, e.key + ".html"), out = path.join(work, e.key + "_raw.png");
  fs.writeFileSync(hp, html);
  execFileSync(CHROME, ["--headless", "--no-sandbox", "--disable-gpu", "--allow-file-access-from-files", "--hide-scrollbars", "--default-background-color=00000000",
    "--force-device-scale-factor=3", "--window-size=1000,260", `--screenshot=${out}`, "file://" + hp], { stdio: "ignore" });
}
console.log("rendered", list.length);
