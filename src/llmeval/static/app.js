const statusEl = document.querySelector("#status");
const regStatus = document.querySelector("#reg-status");
const modelSelect = document.querySelector("#model");
const itemsBox = document.querySelector("#items");
const runButton = document.querySelector("#run");

function setStatus(node, message, isError) {
  node.textContent = message;
  node.classList.toggle("error", Boolean(isError));
}

function formatMs(value) {
  if (value == null || Number.isNaN(value)) return "—";
  return `${value.toFixed(1)} ms`;
}

function formatBytes(value) {
  if (value == null) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function scorePercent(scores, key) {
  if (!scores || scores[key] == null) return "—";
  return `${(scores[key] * 100).toFixed(0)}%`;
}

async function readError(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
    }
    return JSON.stringify(body.detail ?? body);
  } catch {
    return `${response.status} ${response.statusText}`;
  }
}

async function refreshModels(prefer) {
  const response = await fetch("/api/models");
  const models = await response.json();
  const current = prefer || modelSelect.value;
  modelSelect.replaceChildren();
  for (const model of models) {
    const option = document.createElement("option");
    option.value = model.name;
    option.textContent = `${model.name} · ${model.kind}`;
    modelSelect.appendChild(option);
  }
  if ([...modelSelect.options].some((option) => option.value === current)) {
    modelSelect.value = current;
  }
}

async function refreshSystem() {
  const response = await fetch("/api/system");
  if (!response.ok) return;
  const system = await response.json();
  const node = document.querySelector("#system");
  node.textContent = "";
  const lines = [
    `rss ${formatBytes(system.process_rss_bytes)}`,
    `mem ${formatBytes(system.system_memory_used_bytes)} / ${formatBytes(system.system_memory_total_bytes)}`,
    `cpu ${system.cpu_percent.toFixed(0)}%`,
  ];
  lines.forEach((line, index) => {
    if (index) node.appendChild(document.createElement("br"));
    node.appendChild(document.createTextNode(line));
  });
}

function renderReport(report) {
  const latency = report.latency_ms;
  const throughput = report.throughput;
  const cards = [
    ["Normalized", scorePercent(report.scores, "normalized_match"), `${report.completed}/${report.dataset_size} completed`],
    ["p50 latency", latency ? formatMs(latency.p50) : "—", latency ? `p95 ${formatMs(latency.p95)}` : "no successful calls"],
    ["TTFT p50", report.ttft_ms ? formatMs(report.ttft_ms.p50) : "—", "time to first token"],
    ["Output tok/s", throughput ? throughput.output_tokens_per_second.toLocaleString(undefined, { maximumFractionDigits: 1, minimumFractionDigits: 1 }) : "—", report.tokens_estimated ? "token counts estimated" : "usage reported by server"],
    ["Peak RSS", formatBytes(report.memory.peak_bytes), `delta ${formatBytes(report.memory.delta_bytes)}`],
  ];
  const cardHost = document.querySelector("#cards");
  cardHost.replaceChildren();
  for (const [label, value, sub] of cards) {
    const card = document.createElement("article");
    card.className = "card";
    const k = document.createElement("div");
    k.className = "k";
    k.textContent = label;
    const v = document.createElement("div");
    v.className = "v";
    v.textContent = value;
    const s = document.createElement("div");
    s.className = "s";
    s.textContent = sub;
    card.append(k, v, s);
    cardHost.appendChild(card);
  }

  const bars = document.querySelector("#bars");
  bars.replaceChildren();
  const successful = report.items.filter((item) => item.latency_ms != null);
  const slowest = Math.max(...successful.map((item) => item.latency_ms), 0);
  if (!successful.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Every item failed, so there is no latency to plot.";
    bars.appendChild(empty);
  } else {
    const list = document.createElement("div");
    list.className = "bars";
    for (const item of report.items) {
      const row = document.createElement("div");
      row.className = "bar-row";
      const name = document.createElement("div");
      name.textContent = item.id;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = item.latency_ms == null || slowest === 0 ? "0%" : `${(item.latency_ms / slowest) * 100}%`;
      track.appendChild(fill);
      const num = document.createElement("div");
      num.className = "num";
      num.textContent = item.latency_ms == null ? "err" : formatMs(item.latency_ms);
      row.append(name, track, num);
      list.appendChild(row);
    }
    bars.appendChild(list);
  }

  const tableWrap = document.querySelector("#table-wrap");
  tableWrap.replaceChildren();
  const table = document.createElement("table");
  const head = document.createElement("tr");
  ["Item", "Expected", "Output", "F1", "Latency"].forEach((label) => {
    const cell = document.createElement("th");
    cell.textContent = label;
    head.appendChild(cell);
  });
  const thead = document.createElement("thead");
  thead.appendChild(head);
  const tbody = document.createElement("tbody");
  for (const item of report.items) {
    const row = document.createElement("tr");
    const cells = [
      item.id,
      item.expected,
      item.error || item.output || "",
      item.scores ? item.scores.token_f1.toFixed(2) : "—",
      item.latency_ms == null ? "—" : formatMs(item.latency_ms),
    ];
    cells.forEach((value, index) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      if (index === 2) cell.className = item.error ? "output bad" : "output";
      row.appendChild(cell);
    });
    tbody.appendChild(row);
  }
  table.append(thead, tbody);
  tableWrap.appendChild(table);
  document.querySelector("#score-hint").textContent =
    report.scores
      ? `exact ${scorePercent(report.scores, "exact_match")} · contains ${scorePercent(report.scores, "contains")}`
      : "";
}

async function refreshRuns() {
  const response = await fetch("/api/benchmarks");
  const runs = await response.json();
  const host = document.querySelector("#runs");
  host.replaceChildren();
  if (!runs.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No saved runs yet.";
    host.appendChild(empty);
    return;
  }
  for (const run of runs) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    const score = scorePercent(run.scores, "normalized_match");
    button.textContent = `${run.created_at.slice(11, 19)} · ${run.model} · ${score}`;
    button.addEventListener("click", async () => {
      const detail = await fetch(`/api/benchmarks/${run.id}`);
      if (!detail.ok) {
        setStatus(statusEl, await readError(detail), true);
        return;
      }
      renderReport(await detail.json());
      setStatus(statusEl, `Loaded run ${run.id}`, false);
    });
    host.appendChild(button);
  }
}

document.querySelector("#bench-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  let items;
  try {
    items = JSON.parse(itemsBox.value);
    if (!Array.isArray(items)) throw new Error("items must be a JSON array");
  } catch (error) {
    setStatus(statusEl, error.message, true);
    return;
  }
  runButton.disabled = true;
  setStatus(statusEl, "Running…", false);
  try {
    const response = await fetch("/api/benchmarks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelSelect.value,
        max_tokens: Number(document.querySelector("#max-tokens").value),
        temperature: Number(document.querySelector("#temperature").value),
        items,
      }),
    });
    if (!response.ok) {
      setStatus(statusEl, await readError(response), true);
      return;
    }
    const report = await response.json();
    renderReport(report);
    setStatus(statusEl, `Saved run ${report.id}`, false);
    await refreshRuns();
  } catch (error) {
    setStatus(statusEl, error.message, true);
  } finally {
    runButton.disabled = false;
  }
});

document.querySelector("#register-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = {
    name: document.querySelector("#reg-name").value.trim(),
    base_url: document.querySelector("#base-url").value.trim(),
    model_id: document.querySelector("#model-id").value.trim(),
  };
  const response = await fetch("/api/models", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    setStatus(regStatus, await readError(response), true);
    return;
  }
  setStatus(regStatus, `Registered ${body.name}`, false);
  await refreshModels(body.name);
});

async function boot() {
  await refreshModels();
  const sample = await fetch("/api/datasets/sample");
  const payload = await sample.json();
  itemsBox.value = JSON.stringify(payload.items, null, 2);
  await refreshSystem();
  await refreshRuns();
  setInterval(refreshSystem, 2000);
}

boot().catch((error) => setStatus(statusEl, error.message, true));
