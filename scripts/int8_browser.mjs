import assert from "node:assert/strict";
import {createRequire} from "node:module";

const require = createRequire(import.meta.url);
const {chromium} = require(process.env.TIGER_PLAYWRIGHT || "playwright");
const browser = await chromium.launch({headless:true, executablePath:process.env.TIGER_CHROME,
  args:["--disable-background-networking","--disable-dev-shm-usage","--renderer-process-limit=1"]});
try {
  const page = await browser.newPage({viewport:{width:1280,height:900}});
  await page.goto("http://127.0.0.1:8082");
  await page.getByText("Local engine ready").waitFor({timeout:10000});
  const activation = page.getByLabel("Activations");
  assert.equal(await activation.inputValue(), "fp32");
  await activation.selectOption("int8_vnni");
  await page.getByRole("button", {name:"Run inference"}).click();
  await page.getByRole("alert").getByText("Experimental INT8 requires target-only decoding and serial prefill.").waitFor();
  await page.locator("#prefill").selectOption("serial");
  await page.locator("#prompt").fill("ab");
  await page.locator("#limit").fill("1");
  await page.getByRole("button", {name:"Run inference"}).click();
  await page.waitForFunction(() => document.querySelector("#state").dataset.phase === "completed", null, {timeout:10000});
  assert.match(await page.locator("#isa").textContent(), /^INT8\/VNNI body/);
  console.log("Experimental selector, validation and actual native VNNI telemetry passed");
} finally {
  await browser.close();
}
