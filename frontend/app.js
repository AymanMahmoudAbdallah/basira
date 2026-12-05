/* Basira frontend. Plain JavaScript, no build step, no secrets.
   API location + token come from (1) the URL fragment of a connect link, (2) local storage,
   (3) config.json "apiBaseUrl" (URL only). All paths are relative so it works under
   https://USER.github.io/REPO/ . All dynamic text is inserted with textContent. */
(function () {
  "use strict";
  var OFFLINE_MSG = "Basira AI backend is currently offline. Please try again when the Kaggle runtime is active.";
  var LS_URL = "basira.apiUrl", LS_TOKEN = "basira.token", SS_JOB = "basira.activeJob";
  var $ = function (id) { return document.getElementById(id); };

  var state = { apiUrl: "", token: "", health: null, online: false, file: null, fileOk: false,
                classesLoaded: false, maxMb: 95, exts: [".mp4", ".avi", ".mov"], busy: false, pollTimer: null };

  /* ---------- helpers ---------- */
  function el(tag, text, cls) { var e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
  function fmtBytes(b) { return b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB"; }
  function fmtSec(s) { return (s == null || isNaN(s)) ? "n/a" : s.toFixed(2) + " s"; }
  function normUrl(u) { return String(u || "").trim().replace(/\/+$/, ""); }
  function authHeaders() { return state.token ? { "Authorization": "Bearer " + state.token } : {}; }

  function api(path, opts) {
    opts = opts || {};
    var ctl = new AbortController();
    var t = setTimeout(function () { ctl.abort(); }, opts.timeout || 12000);
    var init = { method: opts.method || "GET", headers: Object.assign({}, authHeaders(), opts.headers || {}), signal: ctl.signal, mode: "cors" };
    if (opts.body) init.body = opts.body;
    return fetch(state.apiUrl + path, init).then(function (r) {
      clearTimeout(t);
      return r.text().then(function (txt) {
        var data = null; try { data = txt ? JSON.parse(txt) : null; } catch (e) { /* non-JSON (e.g. tunnel error page) */ }
        return { ok: r.ok, status: r.status, data: data };
      });
    }, function (e) { clearTimeout(t); throw e; });
  }
  function errText(res) {
    var d = res.data || {};
    if (d.error && d.error.message) return d.error.message;
    if (typeof d.detail === "string") return d.detail;
    if (Array.isArray(d.detail)) return d.detail.map(function (x) { return x.msg; }).join("; ");
    return "Request failed (HTTP " + res.status + ").";
  }

  /* ---------- connection config ---------- */
  function readFragment() {
    if (!location.hash || location.hash.length < 2) return;
    var p = new URLSearchParams(location.hash.slice(1));
    var u = p.get("api"), t = p.get("token");
    if (u && /^https:\/\/|^http:\/\/(localhost|127\.0\.0\.1)/.test(u)) { localStorage.setItem(LS_URL, normUrl(u)); }
    if (t) { localStorage.setItem(LS_TOKEN, t); }
    if (u || t) history.replaceState(null, "", location.pathname + location.search); // drop the token from the address bar
  }
  function loadConfig() {
    readFragment();
    state.apiUrl = normUrl(localStorage.getItem(LS_URL));
    state.token = localStorage.getItem(LS_TOKEN) || "";
    if (state.apiUrl) return Promise.resolve();
    return fetch("./config.json", { cache: "no-store" }).then(function (r) { return r.ok ? r.json() : {}; })
      .then(function (c) { state.apiUrl = normUrl(c.apiBaseUrl); }, function () { /* no config */ });
  }
  function setBadge(kind, text) {
    $("conn-badge").className = "badge badge-" + kind;
    $("conn-badge-text").textContent = text;
  }

  /* ---------- health ---------- */
  function checkHealth() {
    if (!state.apiUrl) {
      state.online = false; state.health = null;
      setBadge("unknown", "Not connected");
      $("conn-message").textContent = "No backend address yet. Open the connect link printed by the Kaggle notebook, or connect manually below.";
      $("conn-details").open = true;
      updateAnalyze(); return Promise.resolve();
    }
    return api("/health", { timeout: 9000 }).then(function (res) {
      if (!res.ok || !res.data || res.data.backend !== "running") throw new Error("bad health");
      state.health = res.data; state.online = true;
      var h = res.data;
      state.maxMb = (h.limits && h.limits.max_upload_mb) || state.maxMb;
      if (h.limits && h.limits.allowed_extensions) state.exts = h.limits.allowed_extensions;
      $("max-size").textContent = state.maxMb;
      $("allowed-ext").textContent = state.exts.join(", ");
      if (h.pipeline_ready) {
        setBadge("ready", "Backend online, models ready");
        $("conn-message").textContent = "Connected. Detector: " + ((h.models.detector || {}).status || "?") + ", VLM: " + ((h.models.vlm || {}).status || "?") +
          ", GPUs: " + ((h.gpu || {}).count || 0) + ", queue: " + h.queue.queued + " waiting / " + h.queue.running + " running.";
      } else if (h.pipeline_state === "failed") {
        setBadge("offline", "Backend online, models failed");
        $("conn-message").textContent = h.init_error || "Model initialization failed.";
      } else {
        setBadge("loading", "Backend online, models loading");
        $("conn-message").textContent = "The backend is running but the AI models are still loading. Analysis is disabled until they are ready.";
      }
      if (!state.classesLoaded) return loadClasses();
    }).catch(function () {
      state.online = false; state.health = null;
      setBadge("offline", "Backend offline");
      $("conn-message").textContent = OFFLINE_MSG;
    }).then(updateAnalyze);
  }
  function loadClasses() {
    return api("/api/classes").then(function (res) {
      if (res.status === 401) { $("conn-message").textContent = "The access token was rejected. Use a fresh connect link from the notebook."; return; }
      if (!res.ok || !res.data) throw new Error("classes");
      var sel = $("target"); clear(sel);
      sel.appendChild(new Option("Select a target object...", ""));
      res.data.classes.forEach(function (c) { sel.appendChild(new Option(c.name, c.name)); });
      sel.disabled = false; state.classesLoaded = true;
    }).catch(function () { /* health loop will retry */ });
  }

  /* ---------- file handling ---------- */
  function showFileError(msg) { var e = $("file-error"); e.textContent = msg || ""; e.hidden = !msg; }
  function chooseFile(f) {
    state.file = null; state.fileOk = false; showFileError("");
    $("preview").hidden = true; if ($("video").src) URL.revokeObjectURL($("video").src);
    if (!f) return updateAnalyze();
    var ext = "." + (f.name.split(".").pop() || "").toLowerCase();
    if (state.exts.indexOf(ext) < 0) { showFileError("Unsupported format " + ext + ". Allowed: " + state.exts.join(", ")); return updateAnalyze(); }
    if (f.size <= 0) { showFileError("The file is empty."); return updateAnalyze(); }
    if (f.size > state.maxMb * 1048576) { showFileError("File is " + fmtBytes(f.size) + ". The limit is " + state.maxMb + " MB."); return updateAnalyze(); }
    state.file = f;
    var v = $("video"), url = URL.createObjectURL(f);
    v.onloadedmetadata = function () {
      var dl = $("meta"); clear(dl);
      [["File", f.name], ["Size", fmtBytes(f.size)], ["Duration", fmtSec(v.duration)], ["Resolution", v.videoWidth + " x " + v.videoHeight]].forEach(function (p) {
        dl.appendChild(el("dt", p[0])); dl.appendChild(el("dd", p[1]));
      });
      state.fileOk = true; updateAnalyze();
    };
    v.onerror = function () { showFileError("This browser cannot play the file for preview. It may still be valid; the backend will check it."); state.fileOk = true;
      var dl = $("meta"); clear(dl); dl.appendChild(el("dt", "File")); dl.appendChild(el("dd", f.name)); dl.appendChild(el("dt", "Size")); dl.appendChild(el("dd", fmtBytes(f.size))); updateAnalyze(); };
    v.src = url; $("preview").hidden = false;
  }
  function updateAnalyze() {
    var ready = state.online && state.health && state.health.pipeline_ready && state.health.queue.accepting;
    var ok = ready && state.fileOk && $("target").value && !state.busy;
    $("analyze").disabled = !ok;
    var hint = "";
    if (!state.online) hint = "Backend is offline or not connected.";
    else if (!state.health.pipeline_ready) hint = "Waiting for the AI models to finish loading.";
    else if (!state.health.queue.accepting) hint = "The analysis queue is full. Try again later.";
    else if (!state.fileOk) hint = "Choose a valid video.";
    else if (!$("target").value) hint = "Choose a target object.";
    else if (state.busy) hint = "An analysis is in progress.";
    $("analyze-hint").textContent = hint;
  }

  /* ---------- submit + polling ---------- */
  function showProgress() { $("progress-card").hidden = false; $("result-card").hidden = true; }
  function renderStages(stages) {
    var ol = $("stages"); clear(ol);
    stages.forEach(function (s) {
      var li = el("li", null, "s-" + s.state);
      li.appendChild(el("span", s.state === "completed" ? "\u2713" : s.state === "running" ? "\u25B6" : "\u25CB", "mark"));
      li.appendChild(el("span", s.label + " (" + (s.state === "completed" ? "completed" : s.state === "running" ? "in progress" : "waiting") + ")"));
      ol.appendChild(li);
    });
  }
  function setLive(t) { $("status-live").textContent = t; }

  function analyze() {
    state.busy = true; updateAnalyze(); showProgress();
    setLive("Uploading video..."); clear($("stages")); $("proc-note").textContent = "";
    var fd = new FormData();
    fd.append("video", state.file, state.file.name);
    fd.append("target_class", $("target").value);
    fd.append("language", $("lang").value);
    $("upload-wrap").hidden = false; $("upload-bar").value = 0;
    var xhr = new XMLHttpRequest();
    xhr.open("POST", state.apiUrl + "/api/analyze");
    xhr.setRequestHeader("Authorization", "Bearer " + state.token);
    xhr.upload.onprogress = function (e) { if (e.lengthComputable) $("upload-bar").value = Math.round(100 * e.loaded / e.total); };
    xhr.onerror = function () { fail(OFFLINE_MSG); };
    xhr.ontimeout = function () { fail("Upload timed out. " + OFFLINE_MSG); };
    xhr.onload = function () {
      var data = null; try { data = JSON.parse(xhr.responseText); } catch (e) {}
      $("upload-wrap").hidden = true;
      if (xhr.status === 202 && data && data.job_id) {
        sessionStorage.setItem(SS_JOB, data.job_id);
        $("job-line").textContent = "Job " + data.job_id;
        poll(data.job_id);
      } else {
        fail(errText({ status: xhr.status, data: data }));
      }
    };
    xhr.send(fd);
  }
  function fail(msg) {
    state.busy = false; clearTimeout(state.pollTimer); sessionStorage.removeItem(SS_JOB);
    $("upload-wrap").hidden = true; setLive(""); showProgress();
    var n = el("p", msg, "notice bad"); n.setAttribute("role", "alert");
    var holder = $("proc-note"); clear(holder); holder.appendChild(n);
    updateAnalyze();
  }
  var missed = 0;
  function poll(jobId) {
    clearTimeout(state.pollTimer);
    api("/api/jobs/" + encodeURIComponent(jobId), { timeout: 10000 }).then(function (res) {
      missed = 0;
      if (res.status === 404) return fail("The backend no longer knows this job. The Kaggle session probably restarted. Please upload again.");
      if (!res.ok) return fail(errText(res));
      var j = res.data; renderStages(j.stages);
      if (j.status === "queued") {
        setLive("Waiting in the queue" + (j.queue_position ? " (position " + j.queue_position + ")" : "") + ".");
      } else if (j.status === "running") {
        var cur = j.stages.filter(function (s) { return s.state === "running"; })[0];
        setLive("Basira is processing your video" + (cur ? ": " + cur.label : "") + ". Elapsed " + Math.round(j.elapsed_sec) + " s.");
        $("proc-note").textContent = "Basira is processing your video. This may take several minutes.";
      }
      if (j.status === "completed") return fetchResult(jobId);
      if (j.status === "failed") return fail((j.error && j.error.message) || "The analysis failed.");
      state.pollTimer = setTimeout(function () { poll(jobId); }, 3000);
    }).catch(function () {
      missed++;
      setLive("Lost contact with the backend (attempt " + missed + "). Retrying...");
      $("proc-note").textContent = OFFLINE_MSG;
      if (missed >= 20) return fail(OFFLINE_MSG);
      state.pollTimer = setTimeout(function () { poll(jobId); }, 5000);
    });
  }
  function fetchResult(jobId) {
    api("/api/jobs/" + encodeURIComponent(jobId) + "/result", { timeout: 20000 }).then(function (res) {
      if (!res.ok) return fail(errText(res));
      state.busy = false; sessionStorage.removeItem(SS_JOB); setLive("Analysis complete."); $("proc-note").textContent = "";
      renderResult(res.data); updateAnalyze();
    }).catch(function () { fail(OFFLINE_MSG); });
  }

  /* ---------- results ---------- */
  function section(title) { var d = el("section"); d.appendChild(el("h3", title)); return d; }
  function kv(dl, k, v) { dl.appendChild(el("dt", k)); dl.appendChild(el("dd", v == null || v === "" ? "n/a" : String(v))); }
  function renderResult(r) {
    var root = $("result"); clear(root);
    var desc = el("p", r.final_description || "No description was produced.", "primary-result");
    desc.setAttribute("dir", "auto"); root.appendChild(desc);

    if (r.is_mock_inference || r.is_mock_vlm) root.appendChild(el("p", "Warning: this result used a test mock, not the real models.", "notice bad"));
    var rec = r.reconciliation;
    if (rec) {
      var tone = rec.overall_certainty === "observed" ? "info" : "warn";
      root.appendChild(el("p", "Evidence certainty: " + rec.overall_certainty.replace(/_/g, " ") + ". Final state of the object: " +
        String(rec.final_video_state).replace(/_/g, " ").toLowerCase() + ". " + (rec.final_state_reason ? "Reason: " + rec.final_state_reason + "." : ""), "notice " + tone));
    }
    var info = section("Summary"), dl = el("dl", null, "meta");
    kv(dl, "Target object", r.target_class);
    kv(dl, "First seen", fmtSec(r.first_seen_sec)); kv(dl, "Last seen", fmtSec(r.last_seen_sec));
    kv(dl, "Processing time", fmtSec((r.diagnostics || {}).total_execution_sec));
    info.appendChild(dl); root.appendChild(info);

    var vlm = r.vlm || {};
    var vs = section("Visual understanding (Qwen2.5-VL)");
    if (vlm.is_valid_structured) {
      var d2 = el("dl", null, "meta");
      kv(d2, "Initial visible state", vlm.initial_visible_state); kv(d2, "Important interactions", vlm.important_interactions);
      kv(d2, "Movement", vlm.movement_summary); kv(d2, "Pickup or placement", vlm.pickup_or_placement_assessment);
      kv(d2, "Final visible state", vlm.last_visible_state); kv(d2, "Uncertain periods", vlm.uncertain_periods);
      vs.appendChild(d2);
      vs.appendChild(el("p", "These fields passed JSON and schema validation, but they are still model claims. The summary above was checked against tracking and event evidence.", "muted small"));
    } else {
      vs.appendChild(el("p", "The model output did not pass structured validation (" + (vlm.valid_chunk_count || 0) + " of " + (vlm.total_chunk_count || 0) + " chunks valid), so its raw claims are not shown as facts. The description above relies on detection, tracking and events.", "notice warn"));
      if ((vlm.validation_errors || []).length) {
        var ul = el("ul"); vlm.validation_errors.slice(0, 8).forEach(function (m) { ul.appendChild(el("li", m)); }); vs.appendChild(ul);
      }
    }
    root.appendChild(vs);

    var ev = section("Temporal events"), evs = r.temporal_events || [];
    if (!evs.length) ev.appendChild(el("p", "No temporal events were extracted."));
    else {
      var wrap = el("div", null, "table-wrap"), tb = el("table"), th = el("tr");
      ["Time", "Event", "Status", "Confidence", "Note"].forEach(function (h) { th.appendChild(el("th", h)); });
      tb.appendChild(th);
      evs.forEach(function (e) {
        var tr = el("tr");
        [fmtSec(e.timestamp_sec), String(e.event_type).replace(/_/g, " ").toLowerCase(), e.uncertainty + " / " + e.event_status, (e.confidence * 100).toFixed(0) + "%", e.uncertainty_reason || ""].forEach(function (c) { tr.appendChild(el("td", c)); });
        tb.appendChild(tr);
      });
      wrap.appendChild(tb); ev.appendChild(wrap);
    }
    root.appendChild(ev);

    if (rec) {
      var rs = section("Evidence and uncertainty");
      var lists = [["Reconciled points", rec.reconciled_summary_points], ["Rejected model claims", rec.rejected_vlm_claims], ["Tracking vs visibility notes", rec.tracking_vs_visibility_notes]];
      lists.forEach(function (p) {
        if (p[1] && p[1].length) { rs.appendChild(el("h4", p[0])); var u = el("ul"); p[1].forEach(function (t) { u.appendChild(el("li", t)); }); rs.appendChild(u); }
      });
      if ((rec.conflicts || []).length) {
        rs.appendChild(el("h4", "Conflicts between sources"));
        var u2 = el("ul"); rec.conflicts.forEach(function (c) { u2.appendChild(el("li", c.conflict_type + ": " + c.description)); }); rs.appendChild(u2);
      }
      rs.appendChild(el("p", "Timeline coverage: " + Math.round((rec.timeline_coverage_ratio || 0) * 100) + "%.", "muted small"));
      root.appendChild(rs);
    }
    if ((r.warnings || []).length) {
      var ws = section("Warnings"), wu = el("ul"); r.warnings.forEach(function (t) { wu.appendChild(el("li", t)); }); ws.appendChild(wu); root.appendChild(ws);
    }
    var dg = el("details"); dg.appendChild(el("summary", "Diagnostics"));
    var pre = el("pre", JSON.stringify(r.diagnostics || {}, null, 2)); dg.appendChild(pre); root.appendChild(dg);

    $("result-card").hidden = false; $("result-card").focus();
  }

  /* ---------- wiring ---------- */
  function init() {
    var drop = $("drop"), input = $("file");
    drop.addEventListener("click", function () { input.click(); });
    drop.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    ["dragenter", "dragover"].forEach(function (n) { drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.add("over"); }); });
    ["dragleave", "drop"].forEach(function (n) { drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.remove("over"); }); });
    drop.addEventListener("drop", function (e) { var f = e.dataTransfer && e.dataTransfer.files[0]; if (f) chooseFile(f); });
    input.addEventListener("change", function () { chooseFile(input.files[0]); });
    $("target").addEventListener("change", updateAnalyze);
    $("analyze").addEventListener("click", analyze);
    $("conn-form").addEventListener("submit", function (e) {
      e.preventDefault();
      var u = normUrl($("api-url").value);
      if (!/^https:\/\/|^http:\/\/(localhost|127\.0\.0\.1)/.test(u)) { $("conn-message").textContent = "The API URL must start with https://"; return; }
      localStorage.setItem(LS_URL, u); localStorage.setItem(LS_TOKEN, $("api-token").value.trim());
      $("api-token").value = ""; state.apiUrl = u; state.token = localStorage.getItem(LS_TOKEN); state.classesLoaded = false; checkHealth();
    });
    $("forget-btn").addEventListener("click", function () {
      localStorage.removeItem(LS_URL); localStorage.removeItem(LS_TOKEN); state.apiUrl = ""; state.token = ""; state.classesLoaded = false;
      var s = $("target"); clear(s); s.appendChild(new Option("Loading classes...", "")); s.disabled = true; checkHealth();
    });
    loadConfig().then(function () {
      if (state.apiUrl) $("api-url").value = state.apiUrl;
      return checkHealth();
    }).then(function () {
      var jid = sessionStorage.getItem(SS_JOB);
      if (jid && state.online) { state.busy = true; showProgress(); $("job-line").textContent = "Job " + jid + " (resumed)"; poll(jid); }
    });
    window.addEventListener("hashchange", function () {   // a new connect link opened on this page
      loadConfig().then(function () { if (state.apiUrl) $("api-url").value = state.apiUrl; state.classesLoaded = false; return checkHealth(); });
    });
    setInterval(function () { if (!state.busy) checkHealth(); }, 15000);
  }
  document.addEventListener("DOMContentLoaded", init);
})();
