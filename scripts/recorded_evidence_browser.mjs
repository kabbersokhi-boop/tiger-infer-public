import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";
import {mkdir} from "node:fs/promises";
import {dirname, join} from "node:path";

const require = createRequire(import.meta.url);
const {chromium} = require(process.env.TIGER_PLAYWRIGHT || "playwright");
const [port, screenshot] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const browser = await chromium.launch({headless:true, executablePath:process.env.TIGER_CHROME,
  args:["--disable-background-networking","--disable-dev-shm-usage","--renderer-process-limit=1"]});
try {
  const page = await browser.newPage({viewport:{width:1440,height:1060}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  const requests = [];
  page.on("request", request => requests.push(request.url()));
  await page.goto(base);
  await page.getByRole("button",{name:"Recorded evidence",exact:true}).click();
  await page.getByRole("heading",{name:"Recorded native execution"}).waitFor();
  await page.getByText(/source commit cb472a108df80b4ffd30abbb84809c8066f883c2/).waitFor();
  const evidence = await (await page.request.get(base + "/api/evidence")).json();
  const raw = await (await page.request.get(base + "/api/evidence/source")).body();
  assert.equal(createHash("sha256").update(raw).digest("hex"), evidence.speculation.source.sha256);
  assert.equal(await page.locator(".recorded-trace details").count(), evidence.speculation.rounds.length);
  assert.equal(await page.locator("#trace details").count(),0);
  assert.equal(await page.locator(".recorded-trace").getByText("2776", {exact:true}).count() > 0, true);
  assert.equal(await page.getByText("Speculative decoding lost on the median pair").count(),1);
  assert.ok(await page.getByText(/single pair/i).first().isVisible());
  assert.ok(await page.getByText("Identical emitted token IDs", {exact:true}).isVisible());
  if (evidence.external) {
    assert.equal(await page.locator(".external-evidence tbody tr").count(), evidence.external.trials.length);
    for (const trial of evidence.external.trials) {
      const response = await page.request.get(base + `/api/evidence/benchmark/${trial.engine}`);
      assert.ok(response.ok());
      assert.equal(createHash("sha256").update(await response.body()).digest("hex"), trial.source.sha256);
    }
  }
  if (screenshot) {
    await mkdir(dirname(screenshot), {recursive:true});
    await page.screenshot({path:screenshot,fullPage:true,animations:"disabled"});
    if (evidence.external) await page.locator(".external-evidence").screenshot({
      path:join(dirname(screenshot),"external-comparison.png"),animations:"disabled"});
  }
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(errors,[]);
  assert.ok(requests.every(url => new URL(url).origin === base));
  console.log("Recorded evidence, hash, render isolation and mobile layout passed");
} finally {
  await browser.close();
}
