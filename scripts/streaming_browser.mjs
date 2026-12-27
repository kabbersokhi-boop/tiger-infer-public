import assert from "node:assert/strict";
import fs from "node:fs";
import {createRequire} from "node:module";

const require = createRequire(import.meta.url);
const {chromium} = require(process.env.TIGER_PLAYWRIGHT || "playwright");
const [port = "8000", kind = "target", output = "reports/screenshots/streaming-http"] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const evidencePath = process.env.TIGER_BROWSER_EVIDENCE;
if (evidencePath) assert.ok(!fs.existsSync(evidencePath), "choose a fresh browser evidence filename");
const real = kind !== "fixture";
const dual = kind === "dual" || kind === "native-dual";
if (real) fs.mkdirSync(output,{recursive:true});
const browser = await chromium.launch({headless:true, executablePath:process.env.TIGER_CHROME,
  args:["--disable-background-networking","--disable-dev-shm-usage","--disable-extensions","--renderer-process-limit=1"]});
const page = await browser.newPage({viewport:{width:1440,height:1060}});
const errors = [];
const used = [];
const captures = [];
page.on("response", response => {
  if (!evidencePath || response.request().method() !== "POST") return;
  const endpoint = new URL(response.url()).pathname;
  if (!["/api/generate","/api/benchmark/compare"].includes(endpoint)) return;
  captures.push((async () => {
    try {
      const raw = await response.text();
      return {endpoint, status:response.status(), events:raw.split("\n")
        .filter(line=>line.startsWith("data: ")).map(line=>JSON.parse(line.slice(6)))};
    } catch (error) { return {endpoint, status:response.status(), error:String(error)}; }
  })());
});
let verdict = "aborted";
page.on("pageerror",error=>errors.push(error.message));
page.on("console",message=>{
  if (message.type() === "error") errors.push(message.text());
});
page.on("request",request=>used.push(request.url()));
const timeout = {timeout:95000};

async function select(label) { await page.getByRole("button",{name:label,exact:true}).first().click(); }
async function screenshot(name, locator = null) {
  if (real) {
    const path = `${output}/${name}.png`;
    assert.ok(!fs.existsSync(path), "choose unused screenshot filenames");
    await (locator || page).screenshot({path,animations:"disabled",timeout:15000});
  }
}
async function completed() {
  await page.waitForFunction(() => ["completed","error","cancelled"].includes(document.querySelector("#state").dataset.phase),null,timeout);
  const state = await page.locator("#state").getAttribute("data-phase");
  assert.equal(state,"completed",await page.locator("#notice").textContent());
}
async function metrics() {
  return (await page.request.get(base + "/api/metrics")).json();
}

try {
  const health = await page.request.get(base + "/health");
  assert.ok(health.ok(), `readiness failed: ${await health.text()}`);
  await page.goto(base);
  await page.getByText("Local engine ready").waitFor(timeout);
  assert.equal(await page.locator("#cores span").count(),4);
  assert.equal(await page.locator("#kv").inputValue(),"paged");
  assert.equal(await page.locator("#prefill").inputValue(),"batched");
  await page.locator("#system-message").fill(dual ? "." : "Answer with only the result.");
  await page.locator("#prompt").fill(dual ? "Continue: one two one two" : "What is 2 + 2?");
  await page.locator("#limit").fill(dual ? "3" : "3");
  if (dual) {
    await page.locator("#mode").selectOption("speculative");
    await page.locator("#k").fill("2");
  }
  await select("Run inference");
  await completed();
  assert.ok((await page.locator("#output").textContent()).trim().length > 0);
  if (kind === "fixture") assert.ok((await page.locator("#output").textContent()).includes("<img"));
  assert.equal(await page.locator("#output img").count(),0);
  assert.ok(await page.locator(".trace-list details").count() >= 1);
  if (real) {
    console.log("output", JSON.stringify(await page.locator("#output").textContent()));
    await screenshot(kind === "native-dual" ? "synthetic-speculative-trace" : dual ? "speculative-trace" : "live-inference");
    if (!dual) await screenshot("hardware-telemetry",page.locator(".hardware"));
  }
  if (!dual) {
    await select("KV cache");
    await page.waitForFunction(() => document.querySelector(".page-grid") !== null,null,timeout);
    const pools = (await metrics()).cache.models;
    assert.equal(await page.locator(".page-grid i").count(),Object.values(pools).reduce((n,m)=>n+m.capacity_pages,0));
    await screenshot("kv-cache");
    await select("Clear my prefixes");
    await page.getByRole("button",{name:/Cleared/}).waitFor(timeout);
    await select("Performance lab");
    await select("Run comparison");
    await page.getByText("Comparison complete").waitFor(timeout);
    await page.getByText("Generated token IDs match").waitFor(timeout);
    assert.equal(await page.locator("tbody tr").count(),2);
    await screenshot("prefix-comparison");
  }
  if (kind === "fixture") {
    await select("Live inference");
    await page.locator("#prompt").fill("!hold");
    await select("Run inference");
    await page.getByText("Prefilling",{exact:true}).waitFor(timeout);
    await page.waitForFunction(() => !document.querySelector("#cancel").disabled,null,timeout);
    await select("Cancel");
    await page.waitForFunction(() => document.querySelector("#state").textContent === "Cancelled",null,timeout);
    await page.locator("#prompt").fill("!thermal");
    await select("Run inference");
    await page.getByRole("alert").getByText("Inference stopped at the thermal guard", {exact:false}).waitFor(timeout);
  }
  await page.setViewportSize({width:390,height:844});
  await select("Live inference");
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(errors,[]);
  assert.ok(used.every(url => new URL(url).origin === base));
  verdict = "completed";
  console.log("Browser checks passed",kind);
} finally {
  if (evidencePath) {
    const observations = await metrics().catch(() => null);
    await browser.close();
    fs.writeFileSync(evidencePath, JSON.stringify({profile:kind, verdict, errors, observations,
                                                   requests:await Promise.all(captures)}, null, 2) + "\n");
  } else {
    await browser.close();
  }
}
