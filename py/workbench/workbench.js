const find = id => document.getElementById(id);
const headers = {"Content-Type": "application/json", "X-Tiger-Client": "workbench"};
const terminal = new Set(["completed", "cancelled", "error"]);
const number = new Intl.NumberFormat("en", {maximumFractionDigits: 1});
let catalog, active = false, currentId, modeOfRun, metricTimer, sampling = false, lastRequest, roundCount = 0;
let comparisonName, deliveryStart, browserToken, browserText, loadedEvidence = false, ready = false;
const seenRounds = new Set();
const stageNames = {request_started:"Starting", prefill_started:"Prefilling", prefill_completed:"Decoding", completed:"Completed", cancelled:"Cancelled", error:"Stopped"};
const presets = [
  "What is 2 + 2? Answer with only the number.",
  "Continue the sequence exactly: one two one two one two.",
  "Write a Python function that adds two numbers. Keep the response short."
];
const codingPresets = [
  ["Write a Python function unique(items) that preserves order and removes duplicates. Return only code.", ""],
  ["Return a SQL query listing each department with its employee count.", "employees(id INTEGER, department TEXT)"],
  ["Explain this traceback and suggest a one-line fix.", "TypeError: can only concatenate str (not \"int\") to str"],
  ["Write one Python unit test for the empty-list behavior.", "def total(items):\n    return sum(items)"],
  ["Fix the off-by-one error. Return only the corrected function.", "def last_index(items):\n    return len(items)"],
];
let presetIndex = 0;
let codingPreset = 0;
const coding = () => find("model").value === "coder";

function contextPending() {
  set("context-used", "—");
  set("context-output", find("limit").value || "—");
  set("context-left", "—");
}

function contextTokens(prompt, context, output) {
  if (!coding() || !Number.isInteger(prompt) || !Number.isInteger(context) || !Number.isInteger(output)) return;
  set("context-used", `${prompt} / ${context}`);
  set("context-output", output);
  set("context-left", context - prompt - output);
}

function element(tag, text, css) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (css) item.className = css;
  return item;
}
function set(id, value) { find(id).textContent = value; }
function format(value, suffix = "") {
  return Number.isFinite(value) ? `${number.format(value)}${suffix}` : "Unavailable";
}
function bytes(value, precision = 1) {
  if (!Number.isFinite(value)) return "Unavailable";
  return value >= 1e9 ? `${(value / 1e9).toFixed(2)} GB` : value >= 1e6 ? `${(value / 1e6).toFixed(precision)} MB` :
    value >= 1e3 ? `${(value / 1e3).toFixed(precision)} kB` : `${value} B`;
}
function milliseconds(value) { return format(value, " ms"); }
function temperature(value) { return format(Number.isFinite(value) ? value / 1000 : null, " °C"); }
function notice(text) {
  find("notice").hidden = !text;
  set("notice", text || "");
}
function state(label, phase = "") {
  set("state", label);
  find("state").dataset.phase = phase;
}
function tab(name) {
  for (const button of document.querySelectorAll("[data-tab]")) {
    if (button.dataset.tab === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
    find(button.dataset.tab).hidden = button.dataset.tab !== name;
  }
  find("hardware-title").closest("aside").hidden = name === "evidence";
  if (name === "evidence") showEvidence();
}
function controls() {
  find("run").disabled = active || !catalog || !ready;
  find("compare").disabled = active || !catalog || !ready;
  find("copy-code").disabled = !find("output").textContent;
  find("clear-cache").disabled = active || !catalog || !ready;
  for (const id of ["cancel", "lab-cancel"]) find(id).disabled = !active || !currentId;
}
function limitModes() {
  const clampContext = catalog.models[find("model").value]?.context ?? 1024;
  find("context").max = clampContext;
  if (Number(find("context").value) > clampContext) find("context").value = clampContext;
  for (const id of ["coding-source", "copy-code", "context-usage"]) find(id).hidden = !coding();
  set("configure", coding() ? "Coding workspace" : "Run configuration");
  set("task-label", coding() ? "Coding task" : "Prompt");
  set("system-label", coding() ? "System instructions" : "System message");
  if (coding()) find("prompt").removeAttribute("maxlength");
  else find("prompt").setAttribute("maxlength", "2048");
  const dual = "draft" in catalog.models && "target" in catalog.models && find("model").value === "target";
  for (const option of find("mode").options) {
    option.disabled = (coding() && option.value !== "serial") || (["speculative", "adaptive"].includes(option.value) && !dual);
  }
  if (find("mode").selectedOptions[0]?.disabled) find("mode").value = "serial";
  find("comparison").querySelector('[value="decode"]').disabled = !dual;
  if (find("comparison").selectedOptions[0]?.disabled) find("comparison").value = "prefix";
}
function requestConfig(compare = false) {
  let content = find("prompt").value;
  if (coding()) {
    if (!content.trim()) throw Error("Enter a coding task.");
    const source = find("source").value;
    if (source) content += "\n\nSource excerpt:\n" + source;
    if (Array.from(content).length > 2048) throw Error("Coding task and source exceed 2,048 characters. Shorten the excerpt.");
  }
  const messages = [{role:"user", content}];
  if (find("system-message").value.trim()) messages.unshift({role:"system",content:find("system-message").value});
  const r = {messages, model:find("model").value, mode:find("mode").value,
    activation_policy:find("activation").value,
    kernel:find("kernel").value, k:Number(find("k").value), kv_backend:find("kv").value,
    prefill_policy:find("prefill").value, prefix_cache:find("prefix").checked && find("kv").value === "paged",
    temperature:Number(find("temperature").value), seed:Number(find("seed").value),
    max_new_tokens:Number(find("limit").value), context:Number(find("context").value)};
  if (["speculative","adaptive"].includes(r.mode)) r.schedule = "delayed";
  if (compare && (r.max_new_tokens > 8 || r.temperature !== 0)) throw Error("Comparisons require greedy decoding and at most eight output tokens.");
  if (compare && comparisonName === "prefix" && r.kv_backend !== "paged") throw Error("Select paged KV for the prefix pair.");
  if (r.activation_policy === "int8_vnni" && (r.mode !== "serial" || r.prefill_policy !== "serial" ||
      (compare && ["prefill", "decode"].includes(comparisonName)))) {
    throw Error("Experimental INT8 requires target-only decoding and serial prefill.");
  }
  return r;
}
async function errorResponse(response) {
  const body = await response.json().catch(() => ({}));
  return body.error?.message || `Local HTTP ${response.status}`;
}
async function post(path, data) {
  return fetch(path, {method:"POST", headers, body:JSON.stringify(data ?? {})});
}
async function initialize() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw Error(await errorResponse(res));
    catalog = await res.json();
    ready = true;
    find("model").replaceChildren(...Object.entries(catalog.models).map(([id, model]) => {
      const option = element("option", model.label);
      option.value = id;
      return option;
    }));
    set("machine", `${catalog.fixture === "synthetic" ? "Native synthetic fixture" : "Tiger Lake"} / ${catalog.placement.physical_cores} physical cores`);
    find("activation-control").hidden = !catalog.activation_policies?.includes("int8_vnni");
    find("cores").replaceChildren(...catalog.placement.worker_cpus.map(cpu => element("span", `CPU ${cpu}`)));
    set("connection", "Local engine ready");
    find("connection-dot").classList.add("ready");
    if (coding()) {
      find("prompt").value = codingPresets[0][0];
      find("limit").value = 64;
      find("context").value = catalog.models.coder.context;
    }
    limitModes();
    contextPending();
  } catch (error) {
    set("connection", "Engine unavailable");
    find("connection-dot").classList.add("failed");
    notice(error.message);
  }
  controls();
  refresh();
}
function meter(id, percent) {
  const root = find(id);
  const value = Number.isFinite(percent) ? Math.max(0, Math.min(100, percent)) : 0;
  // Width is numerical program state, with no input or HTML interpolation.
  root.firstElementChild.style.width = value + "%";
  root.setAttribute("aria-valuenow", Math.round(value));
  if (!Number.isFinite(percent)) root.setAttribute("aria-valuetext", "Unavailable");
  else root.removeAttribute("aria-valuetext");
}
function renderCache(models) {
  const nodes = [];
  for (const [name, stats] of Object.entries(models)) {
    const article = element("article", undefined, "cache-pool");
    article.append(element("h3", `${catalog?.models[name]?.label ?? name} · ${stats.page_size}-token pages`));
    const legend = element("div", undefined, "trace-legend");
    for (const [className, title, count] of [["corrected","Cached inactive",stats.cached_inactive_pages],["accepted","Shared",stats.shared_pages],
      ["","Active private",stats.active_private_pages],["discarded","Free",stats.free_pages]]) {
      legend.append(element("span", `${title} ${count}`, className));
    }
    const grid = element("div", undefined, "page-grid");
    grid.setAttribute("aria-label", `${stats.allocated_pages} of ${stats.capacity_pages} occupied slots`);
    for (const [className, count] of [["private",stats.active_private_pages],["shared",stats.shared_pages],["cached",stats.cached_inactive_pages],["free",stats.free_pages]]) {
      for (let i = 0; i < count; i++) grid.append(element("i", undefined, className));
    }
    const list = element("dl", undefined, "cache-metrics");
    for (const [label, value] of Object.entries({"Reserved pool":bytes(stats.pool_bytes), "Occupied payload":bytes(stats.occupied_bytes),
      "Logical committed":bytes(stats.logical_kv_bytes), "Arena resident":bytes(stats.resident_bytes), "Prefix hits":stats.prefix_hits,
      "Prefix misses":stats.prefix_misses, "Reused prompt tokens":stats.reused_tokens, "Evictions":stats.evicted_entries, "Reclaimed suffix pages":stats.suffix_pages_reclaimed,
      "Copy-on-write pages":stats.cow_pages, "Active / cached references":`${stats.active_references} / ${stats.cached_references}`})) {
      const pair = element("div"); pair.append(element("dt",label), element("dd",value)); list.append(pair);
    }
    article.append(grid,legend,list);
    nodes.push(article);
  }
  find("cache-pools").replaceChildren(...nodes);
}
let initialSwap;
async function refresh() {
  if (sampling) return;
  sampling = true;
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const {system,cache,request,ready: serviceReady} = await res.json();
    ready = serviceReady;
    if (catalog) {
      set("connection", ready ? "Local engine ready" : "Resource hold");
      find("connection-dot").classList.toggle("ready", ready);
      find("connection-dot").classList.toggle("failed", !ready);
      controls();
    }
    const proc = system.process || {};
    set("sample-age", `${system.age_ms > 2000 ? "Stale · " : ""}${Math.round(system.age_ms)} ms old`);
    set("rss", bytes(proc.rss_bytes));
    meter("rss-meter", 100 * proc.rss_bytes / system.rss_limit_bytes);
    set("peak-rss", bytes(proc.peak_rss_bytes));
    set("resident", `${bytes(proc.anonymous_bytes)} / ${bytes(proc.file_backed_bytes)}`);
    set("host-memory", bytes(system.host_available_bytes));
    set("process-swap", bytes(proc.swap_bytes));
    set("temperature-live",temperature(system.package_millicelsius));
    meter("temp-meter", system.package_millicelsius === null ? null : system.package_millicelsius / 1000);
    find("temp-meter").classList.toggle("alarm", system.package_millicelsius >= 95000);
    if (system.host_swap_pages) {
      initialSwap ??= system.host_swap_pages;
      set("host-swap", `+${system.host_swap_pages.pswpin - initialSwap.pswpin} / +${system.host_swap_pages.pswpout - initialSwap.pswpout} pages`);
    } else set("host-swap", "Unavailable");
    if (!lastRequest?.native) {
      set("thresholds",catalog ? `Pause ≤ ${temperature(catalog.serving_pause_millicelsius)} · abort ≤ 100 °C` : "Unavailable");
    }
    if (request && request.request_id === currentId && request.snapshot.native && request.age_ms <= 2000) {
      renderTelemetry(request.snapshot);
    }
    if (cache) renderCache(cache.models);
  } catch {
    set("sample-age", "Last sample · stale");
  } finally {
    sampling = false;
    clearTimeout(metricTimer);
    metricTimer = setTimeout(refresh, 1000);
  }
}
function renderTelemetry(info) {
  if (lastRequest && info.elapsed_ms < lastRequest.elapsed_ms) return;
  lastRequest = info;
  const n = info.native;
  set("ttft", milliseconds(info.first_token_ms));
  set("rate", n.emitted ? format(n.wall_tokens_s, " tok/s") : "—");
  set("reuse", info.prompt_tokens ? `${n.target_reused_prompt_tokens} / ${info.prompt_tokens}` : "—");
  set("native-temp", temperature(n.peak_millicelsius));
  set("cooldown", `${milliseconds(n.cooldown_ms)} / ${milliseconds(n.pacing_ms)}`);
  set("isa", n.vnni_projections ? `INT8/VNNI body · ${info.isa.toUpperCase()} head` : info.isa.toUpperCase());
  set("thresholds", `Pause ${temperature(n.guard_pause_millicelsius)} · resume < ${temperature(n.guard_resume_millicelsius)} · abort ${temperature(n.guard_abort_millicelsius)}`);
}
function roundNode(row) {
  const item = element("details");
  item.open = row.candidate_ids.length > 0 || row.abandoned;
  const summary = `Round ${row.round} · ${row.abandoned ? "abandoned" : row.source === "lookup" ? "prompt lookup" : row.source === "draft" ? "neural draft" : row.source}` +
    (row.candidate_ids.length ? ` · ${row.accepted}/${row.proposed} accepted` : "") + ` · ${milliseconds(row.wall_ms)}`;
  item.append(element("summary", summary));
  const ids = element("div", undefined,"trace-row");
  ids.append(element("b","Candidates"));
  row.candidate_ids.forEach((id,index) => {
    const style = row.abandoned ? "abandoned" : index < row.accepted ? "accepted" :
      index === row.first_rejected ? "rejected" : "discarded";
    ids.append(element("span", String(id), `chip ${style}`));
  });
  if (!row.candidate_ids.length) ids.append(element("span", "—"));
  const emitted = element("div", undefined,"trace-row");
  emitted.append(element("b","Committed"));
  for (const id of row.emitted_ids) emitted.append(element("span", String(id), "chip accepted"));
  if (row.correction != null) emitted.append(element("span", `Correct ${row.correction}`, "chip corrected"));
  if (row.bonus != null) emitted.append(element("span", `Bonus ${row.bonus}`, "chip corrected"));
  if (!row.emitted_ids.length) emitted.append(element("span","—"));
  const fronts = `Target ${row.target_frontier ?? "—"} · draft ${row.draft_frontier ?? "—"}` +
    (row.pending == null ? "" : ` · pending ${row.pending}`);
  item.append(ids, emitted, element("p", `Proposal ${milliseconds(row.proposal_ms)} · verify ${milliseconds(row.verification_ms)} · reconcile ${milliseconds(row.reconciliation_ms)}`, "trace-timing"),
              element("p", fronts + (row.fallback_reason ? ` · ${row.fallback_reason}` : ""), "trace-timing"));
  return item;
}
function addRound(row) {
  const key = `${row.trial ?? ""}/${row.round}`;
  if (seenRounds.has(key)) return;
  seenRounds.add(key);
  find("trace-empty").hidden = true;
  set("round-count", `${++roundCount} ${roundCount === 1 ? "round" : "rounds"}`);
  const container = find("trace");
  container.prepend(roundNode(row));
  while (container.children.length > 20) container.lastElementChild.remove();
}
function comparisonBars(trials) {
  const chart = element("div", undefined, "comparison-bars");
  chart.append(element("h3", "Server first token by trial"));
  const highest = Math.max(...trials.map(trial => trial.metrics.trial_first_token_ms || 0));
  for (const trial of trials) {
    const metrics = trial.metrics, n = metrics.native, ms = metrics.trial_first_token_ms;
    const row = element("div", undefined, "bar-row");
    const track = element("div", undefined, "bar-track");
    const fill = element("div", undefined, `bar-fill ${trial.label === "warm" ? "warm" : ""}`);
    if (highest && ms) fill.style.width = `${ms / highest * 100}%`;
    track.append(fill);
    row.append(element("strong", trial.label.replaceAll("_"," ")), track, element("span", milliseconds(ms)));
    chart.append(row, element("p", `${format(n.target_reused_prompt_tokens)} reused · ${format(n.target_computed_prompt_tokens)} computed prompt tokens`, "quiet"));
  }
  const [cold, warm] = trials;
  if (cold?.label === "cold" && warm?.metrics.trial_first_token_ms > 0) {
    chart.append(element("p", `${format(cold.metrics.trial_first_token_ms / warm.metrics.trial_first_token_ms)}× cold/warm TTFT ratio · single pair`, "accepted"));
    if (Array.isArray(cold.token_ids) && Array.isArray(warm.token_ids)) {
      const same = cold.token_ids.length === warm.token_ids.length && cold.token_ids.every((id, i) => id === warm.token_ids[i]);
      chart.append(element("p", same ? "Identical emitted token IDs" : "Emitted token IDs differ", "quiet"));
    }
  }
  return chart;
}
function comparisonResult(data) {
  const wrapper = element("div",undefined,"table-scroll");
  const table = element("table");
  const caption = element("caption", data.token_ids_equal ? "Generated token IDs match" : "Generated token IDs differ");
  table.append(caption);
  const labels = ["Variant", "Server first token", "Native TTFT", "Prefill", "Prefill excl. waits", "Decode wall", "Decode excl. waits", "Native peak temp", "Process-lifetime peak RSS"];
  const head = element("tr");
  for (const label of labels) head.append(element("th",label));
  const thead = element("thead"); thead.append(head); table.append(thead);
  const rows = element("tbody");
  for (const trial of data.trials) {
    const metrics = trial.metrics, n = metrics.native;
    const values = [trial.label.replaceAll("_"," "), milliseconds(metrics.trial_first_token_ms), milliseconds(n.time_to_first_token_ms),
      milliseconds(n.prefill_ms), milliseconds(Number.isFinite(n.prefill_cooldown_ms) ? n.prefill_ms - n.prefill_cooldown_ms : null),
      format(n.wall_tokens_s," tok/s"),format(n.excluding_cooldown_tokens_s," tok/s"),temperature(n.peak_millicelsius),
      bytes(metrics.process?.peak_rss_bytes)];
    const tr = element("tr");
    for (const value of values) tr.append(element("td",value));
    rows.append(tr);
  }
  table.append(rows); wrapper.append(table);
  find("comparison-result").replaceChildren(comparisonBars(data.trials), wrapper);
}
function onEvent(envelope) {
  const {event,data,request_id} = envelope;
  if (event === "request_started") { currentId = request_id; controls(); }
  const guardAbort = event === "error" && ["memory_guard", "thermal_guard"].includes(data.error?.code);
  if (stageNames[event]) state(guardAbort ? "Guard aborted" : stageNames[event],event);
  if (modeOfRun === "compare") {
    if (data.trial) set("comparison-progress", `${data.trial.replaceAll("_"," ")} · ${stageNames[event] || "Decoding"}`);
    if (event === "completed") { comparisonResult(data); set("comparison-progress","Comparison complete"); }
    if (event === "error" || event === "cancelled") set("comparison-progress",stageNames[event]);
  }
  if (event === "round" && modeOfRun !== "compare") addRound(data);
  if (terminal.has(event) && data.error?.abandoned_round && modeOfRun !== "compare") addRound(data.error.abandoned_round);
  if (event === "prefill_started") contextTokens(data.prompt_tokens, data.context, data.output_budget);
  if (data.error?.code === "context_limit") contextTokens(data.error.prompt_tokens, data.error.context, data.error.output_budget);
  if (event === "prefill_completed" || event === "telemetry") renderTelemetry(data);
  if (terminal.has(event) && data.metrics?.native) renderTelemetry(data.metrics);
  if (event === "token" && modeOfRun !== "compare") {
    if (data.token_id !== null) browserToken ??= performance.now() - deliveryStart;
    if (data.text) {
      browserText ??= performance.now() - deliveryStart;
      find("empty").hidden = true;
      find("output").append(document.createTextNode(data.text));
      controls();
    }
    set("delivery-time", `Browser first ID ${milliseconds(browserToken)} · first text ${milliseconds(browserText)}`);
  }
  if (data.error) notice(data.error.message);
}
async function readEvents(response) {
  if (!response.ok) throw Error(await errorResponse(response));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "", expected = 1, id, ended = false;
  try {
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      pending += value;
      let boundary;
      while ((boundary = pending.indexOf("\n\n")) >= 0) {
        const frame = pending.slice(0,boundary);
        pending = pending.slice(boundary + 2);
        const payload = frame.split("\n").find(line => line.startsWith("data: "));
        if (!payload) continue;
        const event = JSON.parse(payload.slice(6));
        id ??= event.request_id;
        if (event.version !== 1 || event.request_id !== id || event.seq !== expected++ || ended) {
          throw Error("Invalid event sequence from the local engine.");
        }
        onEvent(event);
        ended = terminal.has(event.event);
      }
      if (pending.length > 65536) throw Error("Local event exceeded the browser buffer limit.");
    }
    if (!ended) throw Error("Stream closed before the terminal event.");
  } finally {
    await reader.cancel().catch(() => {});
  }
}
async function execute(compare) {
  if (active || !catalog || !ready || !find("generate-form").reportValidity()) return;
  comparisonName = find("comparison").value;
  try {
    const request = requestConfig(compare);
    active = true;
    currentId = null;
    lastRequest = null;
    seenRounds.clear();
    browserToken = browserText = undefined;
    set("delivery-time", "");
    contextPending();
    modeOfRun = compare ? "compare" : "generate";
    controls();
    notice("");
    state("Connecting");
    if (compare) {
      find("comparison-result").replaceChildren();
      set("comparison-progress", "Starting");
    } else {
      find("output").replaceChildren();
      controls();
      find("trace").replaceChildren();
      find("trace-empty").hidden = find("empty").hidden = false;
      roundCount = 0; set("round-count", "0 rounds");
      for (const id of ["ttft","rate","reuse"]) set(id,"—");
    }
    const path = compare ? "/api/benchmark/compare" : "/api/generate";
    deliveryStart = performance.now();
    await readEvents(await post(path, compare ? {comparison:comparisonName,request} : request));
  } catch (error) {
    state("Stopped","error");
    if (compare) set("comparison-progress","Stopped");
    notice(error.message);
  } finally {
    active = false;
    currentId = null;
    controls();
  }
}
async function cancel() {
  if (!currentId) return;
  try {
    const response = await post(`/api/generate/${currentId}/cancel`);
    if (!response.ok && response.status !== 404) throw Error(await errorResponse(response));
    if (response.ok && active) {
      state("Cancelling","cancelled");
      if (modeOfRun === "compare") set("comparison-progress","Cancelling");
      find("cancel").disabled = find("lab-cancel").disabled = true;
    }
  } catch (error) { notice(error.message); }
}
function sourceLink(path) {
  const ref = element("a", "Recorded JSON");
  ref.href = path;
  return ref;
}
function externalComparison(external) {
  const section = element("section", undefined, "external-evidence");
  section.append(element("h3", "Independent CPU comparison"));
  if (!external) {
    section.append(element("p", "Matched results unavailable", "quiet"));
    return section;
  }
  section.append(element("p", `Official Qwen2.5 0.5B Q4_0 · eight fixed prompt IDs · four physical cores · FP16 KV · one run per engine. ${external.identical_ids ? "Generated IDs match." : "Decode trajectories differ."}`, "quiet"));
  const wrapper = element("div", undefined, "table-scroll");
  const table = element("table");
  const header = element("tr");
  for (const label of ["Engine", "Prefill wall", "Four IDs wall", "Subsequent tok/s", "Sampled peak", "Source"]) header.append(element("th", label));
  const head = element("thead"); head.append(header); table.append(head);
  const body = element("tbody");
  const names = {llama:"llama.cpp", "tiger-avx2":"TigerInfer AVX2", "tiger-avx512":"TigerInfer AVX-512"};
  for (const trial of external.trials) {
    const row = element("tr");
    for (const value of [names[trial.engine], milliseconds(trial.prefill_ms), milliseconds(trial.request_ms),
      format(trial.decode_tokens_s), temperature(trial.sampled_peak_millicelsius)]) row.append(element("td", value));
    const source = element("td"); source.append(sourceLink(`/api/evidence/benchmark/${trial.engine}`)); row.append(source);
    body.append(row);
  }
  table.append(body); wrapper.append(table); section.append(wrapper);
  section.append(element("p", `Pinned upstream commit ${external.llama_commit}. Wall timing includes TigerInfer guard waits. Conditions varied across trials.`, "quiet"));
  return section;
}
async function showEvidence() {
  if (loadedEvidence) return;
  loadedEvidence = true;
  const target = find("evidence-content");
  try {
    const response = await fetch("/api/evidence");
    if (!response.ok) throw Error("Recorded evidence unavailable");
    const {speculation, prefix, negative, external} = await response.json();
    const meta = element("p", `${speculation.draft_model} → ${speculation.target_model} · ${speculation.isa} · delayed K=${speculation.k}`);
    const workload = element("p", `Prompt IDs [${speculation.prompt_ids.join(", ")}] · source commit ${speculation.source.commit}`, "quiet");
    const m = speculation.metrics;
    const stats = element("p", `Decode ${milliseconds(m.wall_ms)} wall / ${milliseconds(m.excluding_cooldown_ms)} excluding waits · native peak ${temperature(m.peak_millicelsius)} · process-lifetime RSS peak ${bytes(speculation.process.peak_rss_bytes)} · process swap ${bytes(speculation.process.swap_bytes)}`, "quiet");
    const trace = element("div", undefined, "recorded-trace");
    for (const row of speculation.rounds) trace.append(roundNode(row));
    const limitations = element("section", undefined, "loss-card");
    limitations.append(element("h3", "Speculative decoding lost on the median pair"),
      element("p", `${format(negative.median_wall_ratio)}× serial throughput with waits · ${format(negative.median_excluding_waits_ratio)}× excluding waits · ${negative.pairs} matched pairs`),
      sourceLink("/api/evidence/study/speculation-cost"));
    target.replaceChildren(meta, workload, stats, sourceLink("/api/evidence/source"),
      trace, limitations, externalComparison(external), element("h3", "Target prefix reuse"), comparisonBars(prefix.trials), sourceLink("/api/evidence/study/prefix"));
  } catch {
    target.replaceChildren(element("p", "Recorded evidence unavailable"));
    loadedEvidence = false;
  }
}
document.querySelectorAll("[data-tab]").forEach(button => button.addEventListener("click",() => tab(button.dataset.tab)));
find("generate-form").addEventListener("submit",event => { event.preventDefault(); execute(false); });
find("compare").addEventListener("click",() => execute(true));
find("cancel").addEventListener("click",cancel);
find("lab-cancel").addEventListener("click",cancel);
find("model").addEventListener("change",limitModes);
find("activation").addEventListener("change", () => { find("activation-note").hidden = find("activation").value !== "int8_vnni"; });
find("kv").addEventListener("change",() => { find("prefix").disabled = find("kv").value === "contiguous"; });
find("preset").addEventListener("click", () => {
  if (coding()) {
    const [task, source] = codingPresets[++codingPreset % codingPresets.length];
    find("prompt").value = task;
    find("source").value = source;
    contextPending();
  } else find("prompt").value = presets[++presetIndex % presets.length];
});
for (const id of ["prompt", "source", "system-message", "context", "limit"]) {
  find(id).addEventListener("input", contextPending);
}
find("copy-code").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(find("output").textContent);
    set("copy-code", "Copied");
    setTimeout(() => set("copy-code", "Copy output"), 1200);
  } catch {
    notice("Clipboard unavailable. Select and copy the output text.");
  }
});
find("clear-cache").addEventListener("click",async () => {
  try {
    const response = await post("/api/cache/clear");
    if (!response.ok) throw Error(await errorResponse(response));
    const result = await response.json();
    notice("");
    set("clear-cache", `Cleared ${result.cleared_entries}`);
    setTimeout(() => set("clear-cache","Clear my prefixes"), 2500);
    refresh();
  } catch (error) { notice(error.message); }
});
initialize();
