import { readFile } from "node:fs/promises";
import { JSDOM } from "jsdom";

const readme = await readFile(process.argv[2], "utf8");
const diagram = readme.match(/^~~~mermaid\n([\s\S]+?)^~~~$/m);
if (!diagram) throw new Error("README architecture diagram is missing");
const dom = new JSDOM("<!doctype html>");
globalThis.window = dom.window;
globalThis.document = dom.window.document;
const { default: mermaid } = await import("mermaid");
mermaid.initialize({ startOnLoad: false, securityLevel: "strict" });
const parsed = await mermaid.parse(diagram[1]);
if (!parsed.diagramType.startsWith("flowchart")) throw new Error("Expected an architecture flowchart");
console.log("README Mermaid flowchart parsed");
