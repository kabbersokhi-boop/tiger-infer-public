import assert from "node:assert/strict";
import {createRequire} from "node:module";

const require = createRequire(import.meta.url);
const {chromium} = require(process.env.TIGER_PLAYWRIGHT || "playwright");
const browser = await chromium.launch({headless:true, executablePath:process.env.TIGER_CHROME,
  args:["--disable-background-networking","--disable-dev-shm-usage","--renderer-process-limit=1"]});
try {
  const page = await browser.newPage({viewport:{width:1440,height:1080},permissions:["clipboard-read","clipboard-write"]});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("http://127.0.0.1:8083");
  await page.getByRole("heading", {name:"Coding workspace", exact:true}).waitFor({timeout:10000});
  assert.equal(await page.locator("#context").inputValue(), "2048");
  assert.equal(await page.locator("#model").inputValue(), "coder");
  assert.equal(await page.locator("#activation-control").isHidden(), true);
  await page.locator("#prompt").fill("Fix");
  await page.locator("#source").fill("x".repeat(2050));
  await page.getByRole("button", {name:"Run inference"}).click();
  await page.getByRole("alert").getByText("Coding task and source exceed 2,048 characters. Shorten the excerpt.").waitFor();
  await page.locator("#source").fill("x=1");
  await page.locator("#context").fill("8");
  await page.locator("#limit").fill("1");
  await page.getByRole("button", {name:"Run inference"}).click();
  await page.getByRole("alert").getByText(/encoded prompt and requested output/).waitFor();
  await page.locator("#context").fill("2048");
  const reply = page.waitForResponse(res => res.url().endsWith("/api/generate") && res.ok());
  await page.getByRole("button", {name:"Run inference"}).click();
  const response = await reply;
  assert.match(response.request().postDataJSON().messages.at(-1).content, /x=1/);
  await page.waitForFunction(() => document.querySelector("#state").dataset.phase === "completed", null, {timeout:10000});
  assert.match(await page.locator("#context-used").textContent(), /\/ 2048/);
  assert.equal(await page.locator("#output").textContent(), 'def sample():\n    return "<literal>"\n');
  assert.equal(await page.locator("#output literal").count(), 0);
  await page.getByRole("button", {name:"Copy output"}).click();
  await page.getByRole("button", {name:"Copied"}).waitFor();
  if (process.argv[2]) await page.screenshot({path:process.argv[2], fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  assert.deepEqual(errors, []);
  console.log("Coder workspace passed using synthetic tokenizer and native model fixture.");
} finally {
  await browser.close();
}
