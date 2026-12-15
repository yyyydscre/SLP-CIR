const http = require("node:http");
const path = require("node:path");
const fs = require("node:fs/promises");
const { createTrialRuntime, WorkbenchError } = require("./runtime/slp-trial");

const trials = createTrialRuntime(__dirname);
const assets = path.join(__dirname, "docs");
const mime = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json" };
const port = Number(process.env.PORT || 4178);

function json(res, status, data) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
  res.end(JSON.stringify(data));
}

async function readFault(req) {
  if (!/^application\/json(?:;|$)/i.test(req.headers["content-type"] || "")) {
    throw new WorkbenchError("SLP_JSON", "Expected application/json", null, 415);
  }
  let body = "";
  for await (const chunk of req) {
    body += chunk;
    if (body.length > 2048) throw new WorkbenchError("SLP_SIZE", "Request too large", null, 413);
  }
  try {
    return JSON.parse(body);
  } catch {
    throw new WorkbenchError("SLP_JSON", "Invalid JSON");
  }
}

async function handle(req, res) {
  const { pathname } = new URL(req.url, "http://127.0.0.1");
  if (req.method === "POST" && pathname === "/api/slp-trials") {
    return json(res, 202, trials.start(await readFault(req)));
  }
  const match = /^\/api\/slp-trials\/([a-f0-9-]{36})(\/replay)?$/.exec(pathname);
  if (match && req.method === "GET") {
    return json(res, 200, match[2] ? trials.replay(match[1]) : trials.read(match[1]));
  }
  if (match && !match[2] && req.method === "DELETE") {
    return json(res, 200, trials.cancel(match[1]));
  }
  const filename = pathname === "/" ? "index.html" : pathname.slice(1);
  const type = mime[path.extname(filename)];
  if (req.method !== "GET" || !type || !/^[a-z0-9._/-]+$/i.test(filename) || filename.includes("..")) {
    return json(res, 404, { error: { message: "Not found" } });
  }
  let data = await fs.readFile(path.join(assets, filename));
  if (filename === "index.html") {
    data = data.toString("utf8").replace("<head>", '<head><meta name="slp-local" content="true">');
  }
  res.writeHead(200, { "Content-Type": `${type}; charset=utf-8` });
  res.end(data);
}

http.createServer((req, res) => {
  handle(req, res).catch(error => {
    if (error instanceof WorkbenchError) return json(res, error.statusCode, { error: { message: error.message } });
    if (error.code === "ENOENT") return json(res, 404, { error: { message: "Not found" } });
    console.error(error);
    json(res, 500, { error: { message: "Server error" } });
  });
}).listen(port, "127.0.0.1", () => console.log(`SLP-CIR http://127.0.0.1:${port}/`));
