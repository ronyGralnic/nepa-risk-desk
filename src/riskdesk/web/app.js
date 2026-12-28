// NEPA Risk Desk UI. Plain JS, no build step. Every server string is inserted with
// textContent (never innerHTML), so text from documents cannot become markup (XSS).
"use strict";

const $ = (sel) => document.querySelector(sel);

async function api(path, { headers = {}, ...options } = {}) {
  // Merge headers explicitly: spreading `options` after `headers` would replace the whole
  // headers object and silently drop Content-Type (the E2E test caught exactly that: 422).
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...headers },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : res.statusText);
  return body;
}

function li(text) {
  const el = document.createElement("li");
  el.textContent = text;
  return el;
}

// ---------------------------------------------------------------- ask (streaming)
function renderCitations(citations) {
  const list = $("#citations");
  list.replaceChildren(...citations.map((c) => li(`${c.title || c.source} — “${c.cited_text.slice(0, 160)}…”`)));
}

function askStream(question) {
  return new Promise((resolve) => {
    const out = $("#answer");
    out.textContent = "";
    $("#citations").replaceChildren();
    const es = new EventSource(`/api/ask/stream?q=${encodeURIComponent(question)}`);
    es.addEventListener("delta", (e) => { out.textContent += JSON.parse(e.data); });
    es.addEventListener("answer", (e) => {
      const answer = JSON.parse(e.data);
      out.textContent = answer.text; // the validated final text replaces the stream
      renderCitations(answer.citations);
      es.close();
      resolve(answer);
    });
    es.onerror = () => { es.close(); out.textContent ||= "Request failed."; resolve(null); };
  });
}

$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  askStream($("#q").value);
});

// ---------------------------------------------------------------- statistics
async function showStats(ptype, level) {
  const [stats, scenario] = await Promise.all([
    api(`/api/stats/${ptype}?review_level=${level}`),
    api(`/api/scenario/${ptype}?review_level=${level}`),
  ]);
  const rows = [
    ["Reviews in sample", stats.n], ["Median years", stats.median_years],
    ["p90 years", stats.p90_years], ["Litigation rate", stats.litigation_rate],
    ["Expected years, current law", scenario.expected_years_current],
    ["Expected years, Senate bill (modelled)", scenario.expected_years_modelled],
  ];
  $("#stats-table tbody").replaceChildren(...rows.map(([k, v]) => {
    const tr = document.createElement("tr");
    const a = document.createElement("td"); a.textContent = k;
    const b = document.createElement("td"); b.textContent = v ?? "–";
    tr.append(a, b);
    return tr;
  }));
  $("#assumptions").replaceChildren(...(scenario.assumptions || []).map(li));
  return { stats, scenario };
}

$("#stats-form").addEventListener("submit", (e) => {
  e.preventDefault();
  showStats($("#ptype").value, $("#plevel").value);
});

// ---------------------------------------------------------------- memo + review
let currentRun = null;

function renderMemo(run) {
  currentRun = run.run_id;
  const v = run.verification || {};
  const status = [
    `Run ${run.run_id} — status: ${run.status}`,
    `Risk: ${run.risk?.level ?? "?"} (score ${run.risk?.score ?? "?"}) · cost $${(run.cost_usd || 0).toFixed(4)}`,
    `Checks: ${v.passed ? "passed" : "need attention"} · citations ${v.citation_count ?? 0}` +
      (v.failed_checks?.length ? ` · failed: ${v.failed_checks.join(", ")}` : "") +
      (v.ungrounded_numbers?.length ? ` · ungrounded numbers ${v.ungrounded_numbers.join(", ")}` : ""),
  ];
  const head = document.createElement("p");
  head.className = "memo-status";
  head.textContent = status.join("\n");
  $("#memo").replaceChildren(head, ...memoNodes(run.memo || ""));
  $("#review-form").hidden = run.status !== "awaiting_review";
}

// The writer structures the memo with "## " headings. Turn those into real headings and
// drop Markdown emphasis, still building nodes with textContent only: no markup from the
// model ever reaches innerHTML.
function memoNodes(memo) {
  const nodes = [];
  let para = [];
  const clean = (s) => s.replace(/\*\*(.+?)\*\*/g, "$1").replace(/^\s*[-*]\s+/, "• ");
  const flush = () => {
    if (!para.length) return;
    const p = document.createElement("p");
    p.textContent = para.map(clean).join("\n");
    nodes.push(p);
    para = [];
  };
  for (const line of memo.split("\n")) {
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/);
    if (heading) {
      flush();
      const h = document.createElement("h3");
      h.textContent = clean(heading[1]);
      nodes.push(h);
    } else if (!line.trim()) {
      flush();
    } else {
      para.push(line);
    }
  }
  flush();
  return nodes;
}

async function draftMemo(brief) {
  $("#memo").textContent = "Planning, researching and writing…";
  const run = await api("/api/memos", { method: "POST", body: JSON.stringify(brief) });
  renderMemo(run);
  return run;
}

$("#memo-form").addEventListener("submit", (e) => {
  e.preventDefault();
  draftMemo(Object.fromEntries(new FormData(e.target).entries()))
    .catch((err) => { $("#memo").textContent = `Error: ${err.message}`; });
});

$("#review-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const decision = e.submitter.value;
  try {
    const run = await api(`/api/memos/${currentRun}/review`, {
      method: "POST",
      headers: { Authorization: `Bearer ${$("#token").value}` },
      body: JSON.stringify({ decision, note: $("#note").value, reviewer: $("#reviewer").value }),
    });
    renderMemo(run);
  } catch (err) {
    $("#memo").textContent += `\n\nReview failed: ${err.message}`;
  }
});

// ---------------------------------------------------------------- WebMCP
// The page exposes its own features as tools to an in-browser agent. Each tool calls the
// same API the buttons use, so there is one code path and one set of server-side checks.
// Approval is intentionally absent: an agent may draft, only a person may sign off.
const PROJECT_TYPES = ["solar", "onshore_wind", "offshore_wind", "transmission",
  "gas_pipeline", "mining", "geothermal"];

const webmcpTools = [
  {
    name: "search_permitting_law",
    description: "Ask a question about US federal permitting law (NEPA, FAST-41, court cases, the Senate permitting bill). Returns a cited answer.",
    inputSchema: { type: "object", properties: { question: { type: "string", minLength: 3, maxLength: 500 } }, required: ["question"] },
    annotations: { readOnlyHint: true },
    execute: async ({ question }) => {
      $("#q").value = question;
      const { answer } = await api("/api/ask", { method: "POST", body: JSON.stringify({ question }) });
      $("#answer").textContent = answer.text;
      renderCitations(answer.citations);
      return JSON.stringify({ text: answer.text, insufficient: answer.insufficient,
        citations: answer.citations.map((c) => c.source) });
    },
  },
  {
    name: "timeline_and_bill_scenario",
    description: "Review-duration statistics (synthetic, calibrated) and the modelled effect of the Senate bill for a project type.",
    inputSchema: { type: "object", properties: {
      project_type: { type: "string", enum: PROJECT_TYPES },
      review_level: { type: "string", enum: ["CE", "EA", "EIS"], default: "EIS" } }, required: ["project_type"] },
    annotations: { readOnlyHint: true },
    execute: async ({ project_type, review_level = "EIS" }) =>
      JSON.stringify(await showStats(project_type, review_level)),
  },
  {
    name: "draft_risk_memo",
    description: "Start the research agent for a project. Returns a draft memo that waits for human approval in this page.",
    inputSchema: { type: "object", properties: {
      name: { type: "string", minLength: 3 }, project_type: { type: "string", enum: PROJECT_TYPES },
      state: { type: "string", minLength: 2 }, federal_nexus: { type: "string", minLength: 3 } },
      required: ["name", "project_type", "state", "federal_nexus"] },
    execute: async (brief) => {
      const run = await draftMemo(brief);
      return JSON.stringify({ run_id: run.run_id, status: run.status, risk: run.risk,
        checks_passed: run.verification?.passed, memo: run.memo });
    },
  },
];

function registerWebMCP() {
  // Chrome exposes the API on document; the draft spec text uses navigator. Support both.
  const mc = document.modelContext || navigator.modelContext;
  const status = $("#webmcp-status");
  if (!mc || typeof mc.registerTool !== "function") {
    status.textContent = "not available in this browser (Chrome with the WebMCP flag)";
    return;
  }
  for (const tool of webmcpTools) mc.registerTool(tool);
  status.textContent = `${webmcpTools.length} tools registered`;
  document.documentElement.dataset.webmcp = "ready";
}

async function loadInfo() {
  try {
    const info = await api("/api/info");
    $("#info").textContent = `LLM: ${info.llm} (${info.model_fast} / ${info.model_writer}) · embeddings: ${info.embedder} · statistics: ${info.statistics}`;
  } catch { /* the page still works without the banner */ }
}

registerWebMCP();
loadInfo();
