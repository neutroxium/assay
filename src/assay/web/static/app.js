/* Workbench page logic: forms, jobs, saved files, routing. Rendering lives in charts.js. */
(function () {
  "use strict";

  const { h, badge, renderResult, detectKind } = window.AssayViews;
  const VIEWS = ["transplant", "audit", "mechanisms", "probe", "runs"];
  const MAX_FILE_BYTES = 16 * 1024 * 1024;
  const POLL_MS = 600;
  const PENDING = new Set(["queued", "running"]);

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  let session = null;
  const watching = {}; // view -> id of the job whose progress it is showing
  const localFiles = []; // saved --json files opened in this page (keeping exact raw_json text)

  // ------------------------------------------------------------------ API
  async function api(path, body) {
    const options = { credentials: "same-origin", cache: "no-store", redirect: "error" };
    if (body !== undefined) {
      options.method = "POST";
      options.headers = { "Content-Type": "application/json", "X-Assay-Token": session ? session.token : "" };
      options.body = body;
      // The page's "no-referrer" policy would make the browser send "Origin: null", which the server refuses.
      options.referrerPolicy = "same-origin";
    }
    let response;
    try {
      response = await fetch(path, options);
    } catch (error) {
      throw new Error("the workbench server is not reachable (is `assay serve` still running?)");
    }
    const payload = await response.json().catch(() => null);
    if (!response.ok || !payload || payload.ok !== true) {
      const message = payload && payload.error ? payload.error : "HTTP " + response.status;
      throw new Error(response.status === 403 ? message + " (reload the page if the server was restarted)" : message);
    }
    return payload;
  }

  // ------------------------------------------------------------------ results
  const resultsOf = (view) => $(`[data-results="${view}"]`);
  const notice = (message) => h("p", { class: "notice", role: "alert", text: message });

  function downloadBlob(content, filename, mimeType) {
    const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
    const link = h("a", { href: url, download: filename });
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function fileStem(name) {
    return String(name || "assay").replace(/\.json$/i, "").replace(/[^A-Za-z0-9._-]+/g, "-").slice(0, 80) || "assay";
  }

  function exportJsonButton(data, name, rawJson) {
    const button = h("button", { type: "button", class: "button-quiet", text: "Export JSON" });
    button.addEventListener("click", () => {
      const content = typeof rawJson === "string"
        ? (rawJson.endsWith("\n") ? rawJson : rawJson + "\n")
        : JSON.stringify(data, null, 2) + "\n";
      downloadBlob(content, fileStem(name) + ".json", "application/json");
    });
    return button;
  }

  function exportReportButton(data, name, fmt, label, rawJson) {
    const button = h("button", { type: "button", class: "button-quiet", text: label });
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      button.disabled = true;
      return button;
    }
    button.addEventListener("click", async () => {
      button.disabled = true;
      const orig = button.textContent;
      button.textContent = "Exporting…";
      try {
        const reqBody = typeof rawJson === "string"
          ? { format: fmt, raw_json: rawJson, title: name }
          : { format: fmt, data, title: name };
        const res = await api("/api/report", JSON.stringify(reqBody));
        downloadBlob(res.content, res.filename || (fileStem(name) + "." + fmt), res.content_type || "text/plain");
      } catch (error) {
        button.title = error.message;
      } finally {
        button.textContent = orig;
        button.disabled = false;
      }
    });
    return button;
  }

  function serializeChartSvg(svg) {
    const clone = svg.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const srcNodes = [svg, ...svg.querySelectorAll("*")];
    const dstNodes = [clone, ...clone.querySelectorAll("*")];
    const props = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-linejoin",
      "stroke-linecap", "font-family", "font-size", "font-weight"];
    for (let i = 0; i < srcNodes.length && i < dstNodes.length; i += 1) {
      const dst = dstNodes[i];
      if (dst.classList && dst.classList.contains("hit")) continue;
      const cs = window.getComputedStyle(srcNodes[i]);
      for (const prop of props) {
        const val = cs.getPropertyValue(prop);
        if (val && val !== "none" && val !== "normal" && val !== "0px") dst.setAttribute(prop, val);
      }
      if (cs.getPropertyValue("fill") === "none") dst.setAttribute("fill", "none");
    }
    for (const hit of [...clone.querySelectorAll(".hit")]) hit.remove();
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone) + "\n";
  }

  function exportSvgButton(rendered, name) {
    const button = h("button", { type: "button", class: "button-quiet", text: "Export SVG" });
    button.addEventListener("click", () => {
      const svg = $('svg[role="img"]', rendered);
      if (!svg) return;
      downloadBlob(serializeChartSvg(svg), fileStem(name) + ".svg", "image/svg+xml");
    });
    queueMicrotask(() => { button.hidden = !$('svg[role="img"]', rendered); });
    return button;
  }

  function resultBlock(data, name, rawJson) {
    const kind = detectKind(data);
    const rendered = renderResult(data);
    return h("div", null,
      h("div", { class: "result-head" },
        h("div", null, h("h2", { text: name }),
          h("p", { class: "subtitle", text: kind === "unknown" ? "unrecognised JSON" : kind.replace(/_/g, " ") })),
        h("div", { class: "actions export-bar" },
          exportJsonButton(data, name, rawJson),
          exportReportButton(data, name, "md", "Export Markdown", rawJson),
          exportReportButton(data, name, "html", "Export HTML", rawJson),
          exportSvgButton(rendered, name))),
      rendered);
  }

  // ------------------------------------------------------------------ jobs
  const STATUS_KIND = { done: "good", error: "bad", cancelled: "warn" };

  function cancelButton(id, after) {
    const button = h("button", { type: "button", class: "button-quiet", text: "Cancel" });
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await api(`/api/jobs/${encodeURIComponent(id)}/cancel`, "{}");
      } catch (error) {
        button.title = error.message;
      }
      if (after) after();
    });
    return button;
  }

  function statusCard(job) {
    const log = (job.log || []).map((l) => (l.level === "info" ? "" : l.level.toUpperCase() + ": ") + l.message);
    const seconds = typeof job.elapsed_seconds === "number" ? job.elapsed_seconds.toFixed(1) + " s" : "";
    const pre = h("pre", { class: "log", text: log.join("\n") });
    const card = h("div", { class: "panel status-card" },
      h("div", { class: "status-head" },
        h("div", { class: "badges" }, badge(job.status, STATUS_KIND[job.status]),
          h("span", { text: job.name }),
          h("span", { class: "hint", text: [seconds, job.forwards ? job.forwards + " forward passes" : ""]
            .filter(Boolean).join(" · ") })),
        PENDING.has(job.status) ? cancelButton(job.id) : null),
      job.error ? notice(job.error) : null,
      job.exit_code && !job.error ? notice("The check failed (exit " + job.exit_code + "): read the result with care.")
        : null,
      log.length ? pre : null);
    queueMicrotask(() => { pre.scrollTop = pre.scrollHeight; });
    return card;
  }

  async function watch(id, view) {
    watching[view] = id;
    const container = resultsOf(view);
    container.replaceChildren(h("p", { class: "hint", text: "Submitting…" }));
    const card = h("div");
    let shown = "";
    while (watching[view] === id) {
      let job;
      try {
        job = (await api(`/api/jobs/${encodeURIComponent(id)}`)).job;
      } catch (error) {
        if (watching[view] === id) container.replaceChildren(notice(error.message));
        return;
      }
      if (watching[view] !== id) return;
      const state = JSON.stringify([job.status, job.forwards, job.log.length, job.elapsed_seconds]);
      if (state !== shown) {
        shown = state;
        card.replaceChildren(...(job.imported ? [] : [statusCard(job)])); // a preloaded file never ran
        if (!card.isConnected) container.replaceChildren(card);
      }
      if (!PENDING.has(job.status)) {
        if (job.result !== null && job.result !== undefined) container.appendChild(resultBlock(job.result, job.name));
        return;
      }
      await sleep(POLL_MS);
    }
  }

  // ------------------------------------------------------------------ forms
  function collect(form) {
    const params = {};
    for (const field of $$("[data-param]", form)) {
      if (field.disabled) continue;
      const name = field.dataset.param;
      const kind = field.dataset.kind;
      if (kind === "flag") {
        if (field.checked) params[name] = true;
      } else if (kind === "bool") {
        params[name] = field.checked;
      } else if (kind === "lines") {
        const lines = field.value.split(/\r?\n/).filter((line) => line.trim() !== "");
        if (lines.length) params[name] = lines;
      } else if (field.value.trim() !== "") {
        params[name] = field.value.trim();
      }
    }
    return params;
  }

  const transplantMode = () => $('#tp-mode input:checked').value;

  function syncTransplantMode() {
    const mode = transplantMode();
    for (const label of $$("#view-transplant [data-mode]")) {
      const active = label.dataset.mode.split(" ").includes(mode);
      label.hidden = !active;
      for (const field of $$("[data-param]", label)) field.disabled = !active;
    }
  }

  async function submit(form) {
    const verb = form.dataset.verb;
    const view = form.closest(".view").id.replace("view-", "");
    const params = collect(form);
    if (verb === "transplant" && transplantMode() === "tiny") params.tiny = true;
    if (verb === "decompose" && !params.pos_texts && !params.neg_texts) params.preset = "injection";
    if (verb === "scan" && params.mode === "contrastive" && !params.preset && !params.pos_texts && !params.neg_texts) {
      params.preset = "injection";
    }
    if (verb === "features" && params.mode === "sae") {
      delete params.preset;
      delete params.pos_texts;
      delete params.neg_texts;
    }
    const button = $('button[type="submit"]', form);
    button.disabled = true;
    try {
      const { job } = await api("/api/run", JSON.stringify({ verb, params }));
      watch(job.id, view);
      resultsOf(view).scrollIntoView({ block: "nearest" });
    } catch (error) {
      watching[view] = null;
      resultsOf(view).replaceChildren(notice(error.message));
    } finally {
      button.disabled = false;
    }
  }

  const DEMO_PRESETS = {
    transplant_full: {
      mode: "tiny",
      values: { n_controls: "4", seed: "0" },
      flags: { layer_profile: true, procrustes: true, synergy: true, run_necessity: true, run_quartiles: true },
    },
    audit_demo: {
      values: { recipe: "L1 N5 +1.0 L2 N9 -0.5", n_controls: "5", n_mixtures: "5", gen_tokens: "8", seed: "0" },
      flags: { tiny: true, run_position_split: true },
    },
    scan_contrastive: {
      values: { mode: "contrastive", layers: "0,1", preset: "factual_vs_math", k: "6", n_perm: "9",
        recipe_k: "3", seed: "0" },
      flags: { tiny: true, emit_recipe: true },
    },
    erase_demo: {
      values: { layer: "1", preset: "factual_vs_math", strength: "1.0", n_controls: "5", seed: "0" },
      flags: { tiny: true, compile_check: true },
    },
    trajectory_steered: {
      values: { recipe: "L2 N5 +1.0",
        texts: "The river rose over its banks today.\nA small creek feeds the lake below the hills." },
      flags: { tiny: true, token_grid: false },
    },
    verify_demo: {
      values: { ref: "L1 N5,9", mode: "add", value: "0.5", n_controls: "5", seed: "0" },
      flags: { tiny: true },
    },
    patch_circuit_demo: {
      values: { mode: "", preset: "", k_heads: "2", n_controls: "3", train_frac: "0.5", seed: "0" },
      flags: { tiny: true, compile_check: true },
    },
    patch_atp_demo: {
      values: { mode: "atp", preset: "", verify_top_k: "3", n_controls: "3", seed: "0" },
      flags: { tiny: true, compile_check: false },
    },
    patch_mediators_demo: {
      values: { mode: "mediators", preset: "", k_heads: "2", n_controls: "3", train_frac: "0.5", seed: "0" },
      flags: { tiny: true, compile_check: false },
    },
    features_lrh_demo: {
      values: { mode: "", layer: "1", preset: "factual_vs_math", dose: "1.0", n_controls: "3", n_perm: "5", seed: "0" },
      flags: { tiny: true, use_tiny_sae: false },
    },
    features_compare_demo: {
      values: { mode: "compare", layer: "1", preset: "factual_vs_math", n_controls: "3", n_ica: "4", seed: "0" },
      flags: { tiny: true, use_tiny_sae: false },
    },
    features_sae_demo: {
      values: { mode: "sae", layer: "1", preset: "", feature_idx: "0", n_controls: "3", n_mixtures: "3", seed: "0" },
      flags: { tiny: true, use_tiny_sae: false },
    },
    geometry_align_demo: {
      values: { mode: "align", target_model: "", n_perm: "3", seed: "0" },
      flags: { tiny: true, run_procrustes: true, include_bos: false },
    },
    geometry_tuned_lens_demo: {
      values: { mode: "tuned_lens", target_model: "", ridge_alpha: "1.0", n_perm: "3", seed: "0" },
      flags: { tiny: true, include_bos: false },
    },
    geometry_spectrum_demo: {
      values: { mode: "", target_model: "", seed: "0" },
      flags: { tiny: true, include_bos: false },
    },
    hybrid_transfer_demo: {
      values: { mode: "", placebo_scales: "1.0,1.25,1.5", lanes: "", n_controls: "3", seed: "0" },
      flags: { tiny: true },
    },
    hybrid_lanes_demo: {
      values: { mode: "lanes", placebo_scales: "", lanes: "0", n_controls: "3", seed: "0" },
      flags: { tiny: true },
    },
    loop_persistence_demo: {
      values: { mode: "", pass_idx: "1", layer: "0", neuron: "0", dose: "1.0", doses: "", n_controls: "3", seed: "0" },
      flags: { tiny: true },
    },
    loop_geometry_demo: {
      values: { mode: "geometry", pass_idx: "0", layer: "0", neuron: "0", doses: "0.5,1.0,2.0", n_controls: "3", seed: "0" },
      flags: { tiny: true },
    },
    moe_routing_demo: {
      values: { mode: "", layers: "", experts: "", seed: "0" },
      flags: { tiny: true, compile_check: false },
    },
    moe_knockout_demo: {
      values: { mode: "knockout", layers: "0", experts: "0,1", n_controls: "4", seed: "0" },
      flags: { tiny: true, compile_check: true },
    },
  };

  function applyDemoPreset(form, key) {
    const preset = DEMO_PRESETS[key];
    if (!preset) return;
    if (preset.mode) {
      const radio = $(`#tp-mode input[value="${preset.mode}"]`);
      if (radio) {
        radio.checked = true;
        syncTransplantMode();
      }
    }
    for (const [param, val] of Object.entries(preset.values || {})) {
      const el = $(`[data-param="${param}"]`, form);
      if (el) el.value = val;
    }
    for (const [param, checked] of Object.entries(preset.flags || {})) {
      const el = $(`[data-param="${param}"]`, form);
      if (el && el.type === "checkbox") {
        el.checked = Boolean(checked);
        el.dispatchEvent(new Event("change"));
      }
    }
  }

  function setUpForms() {
    const template = $("#model-row");
    for (const slot of $$(".model-row")) {
      slot.appendChild(template.content.cloneNode(true));
      const tiny = $(".tiny-toggle", slot);
      const form = slot.closest("form[data-verb]");
      const fields = $$(".model-input, .dtype-input", slot);
      const targetFields = form ? $$(".target-input", form) : [];
      const sync = () => fields.concat(targetFields).forEach((f) => { f.disabled = tiny.checked; });
      tiny.addEventListener("change", sync);
      sync();
    }
    for (const radio of $$("#tp-mode input")) radio.addEventListener("change", syncTransplantMode);
    syncTransplantMode();
    for (const form of $$("form[data-verb]")) {
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        if (session) submit(form);
      });
    }
    for (const btn of $$("button[data-preset-fill]")) {
      btn.addEventListener("click", () => {
        const form = btn.closest("form[data-verb]");
        if (form) applyDemoPreset(form, btn.dataset.presetFill);
      });
    }
    for (const view of $$(".view")) {
      const tabs = $$(".subtabs button[data-sub]", view);
      const activate = (tab, moveFocus) => {
        for (const other of tabs) {
          const active = other === tab;
          other.setAttribute("aria-selected", String(active));
          other.setAttribute("tabindex", active ? "0" : "-1");
        }
        for (const panel of $$("[data-panel]", view)) panel.hidden = panel.dataset.panel !== tab.dataset.sub;
        if (moveFocus) tab.focus();
      };
      tabs.forEach((tab, idx) => {
        const isInit = tab.getAttribute("aria-selected") === "true";
        tab.setAttribute("tabindex", isInit ? "0" : "-1");
        tab.addEventListener("click", () => activate(tab, false));
        tab.addEventListener("keydown", (event) => {
          let next = -1;
          if (event.key === "ArrowRight") next = (idx + 1) % tabs.length;
          else if (event.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
          else if (event.key === "Home") next = 0;
          else if (event.key === "End") next = tabs.length - 1;
          if (next >= 0) {
            event.preventDefault();
            activate(tabs[next], true);
          }
        });
      });
    }
  }

  // ------------------------------------------------------------------ runs and saved files
  let runsTimer = null;
  let selectedRun = "";
  let comparableRuns = [];

  function syncCompareSelects(rows) {
    const selA = $("#compare-a");
    const selB = $("#compare-b");
    const go = $("#compare-go");
    const hint = $("#compare-hint");
    if (!selA || !selB || !go) return;
    comparableRuns = rows.filter((r) => r.status === "done");
    const prevA = selA.value;
    const prevB = selB.value;
    const makeOpts = (selected) => comparableRuns.map((r) => {
      const opt = h("option", { value: r.id, text: (r.imported ? "[file] " : "") + r.name });
      if (r.id === selected) opt.selected = true;
      return opt;
    });
    const pickA = comparableRuns.some((r) => r.id === prevA) ? prevA : (comparableRuns[0] ? comparableRuns[0].id : "");
    const fallbackB = comparableRuns.length > 1 ? comparableRuns[1].id : pickA;
    const pickB = comparableRuns.some((r) => r.id === prevB) ? prevB : fallbackB;
    selA.replaceChildren(...makeOpts(pickA));
    selB.replaceChildren(...makeOpts(pickB));
    const ready = comparableRuns.length >= 2;
    selA.disabled = !ready;
    selB.disabled = !ready;
    go.disabled = !ready;
    if (hint) hint.textContent = ready ? `${comparableRuns.length} completed runs available.`
      : "Need at least two completed runs.";
  }

  function resolveCompareArg(id) {
    const local = localFiles.find((f) => f.id === id);
    if (local) return { raw: local.raw_json, label: local.name };
    const found = comparableRuns.find((r) => r.id === id);
    return { ref: id, label: found ? found.name : id };
  }

  function setUpCompare() {
    const go = $("#compare-go");
    const out = $("#compare-output");
    if (!go || !out) return;
    go.addEventListener("click", async () => {
      const idA = $("#compare-a").value;
      const idB = $("#compare-b").value;
      if (!idA || !idB) return;
      const a = resolveCompareArg(idA);
      const b = resolveCompareArg(idB);
      go.disabled = true;
      out.replaceChildren(h("p", { class: "hint", text: "Comparing…" }));
      try {
        const reqBody = { label_a: a.label, label_b: b.label };
        if (typeof a.raw === "string") reqBody.raw_a = a.raw;
        else reqBody.a = a.ref;
        if (typeof b.raw === "string") reqBody.raw_b = b.raw;
        else reqBody.b = b.ref;
        const res = await api("/api/compare", JSON.stringify(reqBody));
        out.replaceChildren(resultBlock(res.comparison, `Compare: ${a.label} vs ${b.label}`));
      } catch (error) {
        out.replaceChildren(notice(error.message));
      } finally {
        go.disabled = comparableRuns.length < 2;
      }
    });
  }

  function runRow(entry) {
    const open = h("button", { type: "button", class: "button-quiet", text: "Open" });
    open.addEventListener("click", () => { location.hash = "#runs/" + entry.id; });
    const label = entry.imported ? "file" : entry.status;
    return h("tr", null,
      h("td", null, badge(label, STATUS_KIND[entry.status])),
      h("td", { class: "wrap", text: entry.name }),
      h("td", { class: "num", text: typeof entry.elapsed_seconds === "number" && !entry.imported
        ? entry.elapsed_seconds.toFixed(1) : "" }),
      h("td", { class: "num", text: entry.forwards || "" }),
      h("td", null, h("div", { class: "actions" }, open,
        PENDING.has(entry.status) ? cancelButton(entry.id, refreshRuns) : null)));
  }

  async function refreshRuns() {
    clearTimeout(runsTimer);
    let jobs = [];
    let failure = null;
    try {
      jobs = (await api("/api/jobs")).jobs;
    } catch (error) {
      failure = error.message;
    }
    const local = localFiles.map((f) => ({ id: f.id, name: f.name, status: "done", imported: true })).reverse();
    const rows = local.concat(jobs);
    $("#runs-body").replaceChildren(...rows.map(runRow));
    syncCompareSelects(rows);
    const empty = $("#runs-empty");
    empty.hidden = rows.length > 0 && !failure;
    empty.textContent = failure || "No runs yet.";
    clearTimeout(runsTimer);
    if (!$("#view-runs").hidden && jobs.some((j) => PENDING.has(j.status))) runsTimer = setTimeout(refreshRuns, 1500);
  }

  function openRun(id) {
    if (!id || id === selectedRun) return;
    selectedRun = id;
    const local = localFiles.find((f) => f.id === id);
    if (local) {
      watching.runs = id;
      resultsOf("runs").replaceChildren(resultBlock(local.data, local.name, local.raw_json));
    } else {
      watch(id, "runs");
    }
    resultsOf("runs").scrollIntoView({ block: "start" });
  }

  async function readSaved(file) {
    if (file.size > MAX_FILE_BYTES) throw new Error(`over the ${MAX_FILE_BYTES / 1048576} MiB limit`);
    const raw_json = await file.text(); // UTF-8 decoding already drops a byte-order mark
    const data = (await api("/api/inspect-json", JSON.stringify({ raw_json }))).data;
    return { data, raw_json };
  }

  async function openFiles(files) {
    const failures = [];
    let first = null;
    for (const file of [...files].slice(0, 20)) {
      try {
        const { data, raw_json } = await readSaved(file);
        const id = "local-" + (localFiles.length + 1);
        localFiles.push({ id, name: file.name, data, raw_json });
        first = first || id;
      } catch (error) {
        failures.push(`${file.name}: ${error.message}`);
      }
    }
    await refreshRuns();
    if (first) {
      selectedRun = "";
      if (location.hash === "#runs/" + first) openRun(first);
      else location.hash = "#runs/" + first;
    }
    if (failures.length) resultsOf("runs").prepend(...failures.map(notice));
  }

  function setUpFiles() {
    const drop = $("#drop");
    const input = $("#file");
    // A file dropped anywhere else must not navigate the page away from the workbench.
    for (const type of ["dragover", "drop"]) window.addEventListener(type, (event) => event.preventDefault());
    drop.addEventListener("dragover", () => drop.classList.add("over"));
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (event) => {
      drop.classList.remove("over");
      if (event.dataTransfer) openFiles(event.dataTransfer.files);
    });
    input.addEventListener("change", () => {
      openFiles(input.files).finally(() => { input.value = ""; });
    });
  }

  // ------------------------------------------------------------------ routing and theme
  function route() {
    const [name, id] = location.hash.slice(1).split("/");
    const view = VIEWS.includes(name) ? name : "transplant";
    for (const v of VIEWS) $("#view-" + v).hidden = v !== view;
    for (const link of $$(".tabs a")) {
      if (link.dataset.view === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (view === "runs" && session) {
      refreshRuns();
      openRun(id);
    }
  }

  function setUpTheme() {
    const button = $("#theme");
    const order = ["system", "light", "dark"];
    let theme = "system";
    try {
      const stored = localStorage.getItem("assay-theme");
      if (order.includes(stored)) theme = stored;
    } catch (error) { /* storage may be blocked */ }
    const apply = () => {
      if (theme === "system") document.documentElement.removeAttribute("data-theme");
      else document.documentElement.setAttribute("data-theme", theme);
      button.textContent = "Theme: " + theme;
    };
    button.addEventListener("click", () => {
      theme = order[(order.indexOf(theme) + 1) % order.length];
      apply();
      try {
        localStorage.setItem("assay-theme", theme);
      } catch (error) { /* storage may be blocked */ }
    });
    apply();
  }

  async function boot() {
    setUpTheme();
    setUpForms();
    setUpFiles();
    setUpCompare();
    window.addEventListener("hashchange", route);
    route();
    try {
      session = await api("/api/session");
    } catch (error) {
      const box = $("#boot-error");
      box.textContent = "Could not start: " + error.message;
      box.hidden = false;
      return;
    }
    $("#version").textContent = "v" + session.version;
    $("#flag-remote").hidden = !session.allow_remote_code;
    $("#flag-pickle").hidden = !session.allow_pickle;
    if (!$("#tp-base").value) $("#tp-base").value = session.default_transplant_base;
    for (const input of $$(".model-input")) input.placeholder = "default: " + session.default_model;
    if (!location.hash && session.preloaded_runs.length) location.hash = "#runs/" + session.preloaded_runs[0].id;
    else route();
  }

  boot();
})();
