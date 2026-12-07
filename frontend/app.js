/* BASIRA frontend. Plain JavaScript, no build step, no secrets in the page.
   Screens: settings -> upload -> loading (real per-stage progress) -> description.
   The API address comes from the URL fragment, local storage, config.json or this page's own
   origin. The access token comes from the fragment or local storage. */
(function () {
  "use strict";
  var LS_URL = "basira.apiUrl", LS_TOKEN = "basira.token", LS_LANG = "basira.lang", SS_JOB = "basira.activeJob";
  var OFFLINE = "The Basira backend is not answering. Check the API address in settings and whether the notebook session is still running.";
  var $ = function (id) { return document.getElementById(id); };

  var screens = {
    settings: $("screen-settings"), upload: $("screen-upload"),
    loading: $("screen-loading"), result: $("screen-result")
  };
  var state = {
    apiUrl: "", token: "", lang: "en", health: null, reachable: false, ready: false,
    classes: [], file: null, fileOk: false, maxMb: 95, exts: [".mp4", ".avi", ".mov"],
    busy: false, pollTimer: null, missed: 0, steps: [], uploadPct: null
  };

  /* ---------- small helpers ---------- */
  function el(tag, text, cls) {
    var e = document.createElement(tag);
    if (text != null) { e.textContent = text; }
    if (cls) { e.className = cls; }
    return e;
  }
  function clear(n) { while (n && n.firstChild) { n.removeChild(n.firstChild); } }
  function fmtBytes(b) {
    if (!b && b !== 0) { return "n/a"; }
    return b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
  }
  function fmtSec(s) { return (s == null || isNaN(s)) ? "n/a" : Number(s).toFixed(2) + " s"; }
  function normUrl(u) { return String(u || "").trim().replace(/\/+$/, ""); }
  function authHeaders() { return state.token ? { "Authorization": "Bearer " + state.token } : {}; }
  function setStatus(node, text, cls) {
    node.textContent = text || "";
    node.className = "status" + (cls ? " " + cls : "");
  }

  function api(path, opts) {
    opts = opts || {};
    var ctl = new AbortController();
    var timer = setTimeout(function () { ctl.abort(); }, opts.timeout || 15000);
    var init = {
      method: opts.method || "GET",
      headers: Object.assign({}, authHeaders(), opts.headers || {}),
      signal: ctl.signal, mode: "cors", cache: "no-store"
    };
    if (opts.body) { init.body = opts.body; }
    return fetch(state.apiUrl + path, init).then(function (r) {
      clearTimeout(timer);
      return r.text().then(function (txt) {
        var data = null;
        try { data = txt ? JSON.parse(txt) : null; } catch (e) { data = null; }
        return { ok: r.ok, status: r.status, data: data };
      });
    }, function (e) { clearTimeout(timer); throw e; });
  }
  function errText(res) {
    var d = res.data || {};
    if (d.error && d.error.message) { return d.error.message; }
    if (typeof d.detail === "string") { return d.detail; }
    if (Array.isArray(d.detail)) { return d.detail.map(function (x) { return x.msg || String(x); }).join("; "); }
    if (res.status === 401) { return "The access token was rejected. Copy a fresh token from the notebook link into settings."; }
    return "Request failed (HTTP " + res.status + ").";
  }

  /* ---------- screen navigation ---------- */
  function show(name) {
    Object.keys(screens).forEach(function (k) { screens[k].hidden = (k !== name); });
    window.scrollTo(0, 0);
  }

  /* ---------- configuration ---------- */
  function readFragment() {
    if (!location.hash || location.hash.length < 2) { return false; }
    var p = new URLSearchParams(location.hash.slice(1));
    var u = p.get("api"), t = p.get("token");
    if (u && /^https?:\/\//.test(u)) { localStorage.setItem(LS_URL, normUrl(u)); }
    if (t) { localStorage.setItem(LS_TOKEN, t); }
    if (u || t) { history.replaceState(null, "", location.pathname + location.search); }
    return !!(u || t);
  }
  function loadConfig() {
    var fromFragment = readFragment();
    state.apiUrl = normUrl(localStorage.getItem(LS_URL));
    state.token = localStorage.getItem(LS_TOKEN) || "";
    state.lang = localStorage.getItem(LS_LANG) || "en";
    var done = function () {
      if (!state.apiUrl) { state.apiUrl = location.origin; }   // the page is served by the same API
      $("api-url").value = state.apiUrl;
      $("api-token").value = state.token;
      $("lang").value = state.lang;
    };
    if (state.apiUrl || fromFragment) { done(); return Promise.resolve(); }
    return fetch("./config.json", { cache: "no-store" }).then(function (r) {
      return r.ok ? r.json() : {};
    }).then(function (c) {
      state.apiUrl = normUrl(c && c.apiBaseUrl);
    }, function () { /* no config.json */ }).then(done);
  }

  /* ---------- health ---------- */
  function checkHealth() {
    if (!state.apiUrl) {
      state.reachable = false; state.ready = false;
      return Promise.resolve({ reachable: false, ready: false, reason: "no-url" });
    }
    return api("/health", { timeout: 12000 }).then(function (res) {
      if (res.status === 401) {
        state.reachable = true; state.ready = false; state.health = null;
        setStatus($("settings-status"), "The backend is reachable but rejected the token. Copy the token from the notebook link.", "bad");
        setStatus($("upload-status"), "The access token was rejected. Fix it in settings.", "bad");
        return { reachable: true, ready: false, reason: "auth" };
      }
      if (!res.ok || !res.data || res.data.backend !== "running") { throw new Error("bad health"); }
      var h = res.data;
      state.health = h; state.reachable = true; state.ready = !!h.pipeline_ready;
      if (h.limits) {
        state.maxMb = h.limits.max_upload_mb || state.maxMb;
        state.exts = h.limits.allowed_extensions || state.exts;
        $("drop-limits").textContent = state.exts.join(", ") + " - up to " + state.maxMb + " MB";
      }
      var det = ((h.models || {}).detector || {}).status || "?";
      var vlm = ((h.models || {}).vlm || {}).status || "?";
      var gpu = ((h.gpu || {}).names || []).join(", ") || "no GPU";
      var queue = h.queue || { queued: 0, running: 0, accepting: true };
      if (h.pipeline_ready) {
        setStatus($("settings-status"), "Connected. Models ready (detector " + det + ", VLM " + vlm + ") on " + gpu + ".", "good");
        setStatus($("upload-status"), "Connected. " + queue.queued + " waiting, " + queue.running + " running.", "");
      } else if (h.pipeline_state === "failed") {
        setStatus($("settings-status"), "Connected, but the models failed to load: " + (h.init_error || "unknown error"), "bad");
        setStatus($("upload-status"), "The models failed to load on the server. Analysis is unavailable.", "bad");
      } else {
        setStatus($("settings-status"), "Connected. The models are still loading; analysis unlocks when they are ready.", "");
        setStatus($("upload-status"), "Waiting for the models to finish loading.", "");
      }
      if (!state.classes.length) { return loadClasses().then(function () { return { reachable: true, ready: state.ready }; }); }
      return { reachable: true, ready: state.ready };
    }).catch(function () {
      state.reachable = false; state.ready = false; state.health = null;
      setStatus($("settings-status"), "Cannot reach the backend at this address. " + OFFLINE, "bad");
      setStatus($("upload-status"), "Backend unreachable.", "bad");
      return { reachable: false, ready: false, reason: "offline" };
    }).then(function (r) { updateAnalyze(); return r; });
  }

  function loadClasses() {
    return api("/api/classes").then(function (res) {
      if (!res.ok || !res.data || !res.data.classes) { return; }
      state.classes = res.data.classes;
      var sel = $("target"); clear(sel);
      sel.appendChild(new Option("Choose the object to follow...", ""));
      state.classes.forEach(function (c) { sel.appendChild(new Option(c.name, c.name)); });
      sel.disabled = false;
    }).catch(function () { /* the health loop retries */ });
  }

  /* ---------- file handling ---------- */
  function showFileError(msg) {
    var n = $("file-error");
    n.textContent = msg || "";
    n.hidden = !msg;
  }
  function chooseFile(f) {
    state.file = null; state.fileOk = false;
    showFileError(""); $("file-meta").hidden = true; clear($("file-meta"));
    if (!f) { return updateAnalyze(); }
    var ext = "." + (String(f.name).split(".").pop() || "").toLowerCase();
    if (state.exts.indexOf(ext) < 0) {
      showFileError("Unsupported format " + ext + ". Allowed: " + state.exts.join(", ") + "."); return updateAnalyze();
    }
    if (!f.size) { showFileError("That file is empty."); return updateAnalyze(); }
    if (f.size > state.maxMb * 1048576) {
      showFileError("That file is " + fmtBytes(f.size) + "; the limit is " + state.maxMb + " MB."); return updateAnalyze();
    }
    state.file = f; state.fileOk = true;
    var dl = $("file-meta"); clear(dl);
    dl.appendChild(el("dt", "File")); dl.appendChild(el("dd", f.name));
    dl.appendChild(el("dt", "Size")); dl.appendChild(el("dd", fmtBytes(f.size)));
    dl.hidden = false;
    var probe = document.createElement("video");
    probe.preload = "metadata";
    probe.onloadedmetadata = function () {
      dl.appendChild(el("dt", "Duration")); dl.appendChild(el("dd", fmtSec(probe.duration)));
      dl.appendChild(el("dt", "Resolution")); dl.appendChild(el("dd", probe.videoWidth + " x " + probe.videoHeight));
      URL.revokeObjectURL(probe.src);
      updateAnalyze();
    };
    probe.onerror = function () {
      dl.appendChild(el("dt", "Preview")); dl.appendChild(el("dd", "This browser cannot preview the file; the server will check it."));
      updateAnalyze();
    };
    probe.src = URL.createObjectURL(f);
    updateAnalyze();
  }
  function updateAnalyze() {
    var ready = state.reachable && state.ready;
    var ok = ready && state.fileOk && $("target").value && !state.busy;
    $("analyze").disabled = !ok;
    if (state.busy) { return; }
    var hint = "";
    if (!state.reachable) { hint = "Backend unreachable. Check settings."; }
    else if (!state.ready) { hint = "The models are still loading on the server."; }
    else if (!state.fileOk) { hint = "Choose a video first."; }
    else if (!$("target").value) { hint = "Choose the object to follow."; }
    if (hint) { setStatus($("upload-status"), hint, state.reachable ? "" : "bad"); }
    else { setStatus($("upload-status"), "Ready to follow " + $("target").value + ".", ""); }
  }

  /* ---------- steps ---------- */
  function uploadStepState() {
    if (state.uploadPct === null) { return "pending"; }
    if (state.uploadPct >= 100) { return "completed"; }
    return "running";
  }
  function buildSteps(stages) {
    var steps = [{ id: "upload", label: "Video upload", state: uploadStepState(), note: null }];
    if (state.uploadPct !== null && state.uploadPct < 100) { steps[0].note = state.uploadPct + "%"; }
    (stages || []).forEach(function (s) {
      steps.push({ id: s.id, label: s.label, state: s.state, note: null });
    });
    return steps;
  }
  function renderSteps() {
    var ol = $("steps"); clear(ol);
    state.steps.forEach(function (s) {
      var li = el("li", null, "s-" + s.state);
      var mark = el("span", s.state === "completed" ? "\u2713" : "", "mark");
      mark.setAttribute("aria-hidden", "true");
      li.appendChild(mark);
      li.appendChild(el("span", s.label, "label"));
      if (s.note) { li.appendChild(el("span", s.note, "note")); }
      li.setAttribute("data-state", s.state);
      ol.appendChild(li);
    });
  }
  function setLive(t) { $("live").textContent = t; }

  /* ---------- submit, upload progress, polling ---------- */
  var CHUNK_THRESHOLD = 8 * 1024 * 1024;   // above this, upload in pieces so no single request runs long
  var CHUNK_RETRIES = 3;

  function startAnalysis() {
    state.busy = true; state.uploadPct = 0; state.missed = 0;
    state.steps = buildSteps(null); renderSteps();
    $("load-actions").hidden = true; $("load-error").hidden = true;
    setLive("Uploading " + state.file.name + "...");
    show("loading");
    updateAnalyze();
    if (state.file.size > CHUNK_THRESHOLD) { startChunked(); } else { startSingle(); }
  }

  function setUploadProgress(pct, note) {
    state.uploadPct = Math.max(0, Math.min(100, Math.round(pct)));
    state.steps = buildSteps(state.lastStages); renderSteps();
    setLive("Uploading " + state.file.name + " - " + state.uploadPct + "%" + (note ? " (" + note + ")" : ""));
  }

  function onJobAccepted(data) {
    state.uploadPct = 100;
    sessionStorage.setItem(SS_JOB, data.job_id);
    state.steps = buildSteps(null); renderSteps();
    setLive("Upload finished. Waiting for the pipeline...");
    poll(data.job_id);
  }

  /* small files: one multipart request, exactly as before */
  function startSingle() {
    var fd = new FormData();
    fd.append("video", state.file, state.file.name);
    fd.append("target_class", $("target").value);
    fd.append("language", state.lang);
    var xhr = new XMLHttpRequest();
    xhr.open("POST", state.apiUrl + "/api/analyze");
    xhr.setRequestHeader("Authorization", "Bearer " + state.token);
    xhr.upload.onprogress = function (e) {
      if (!e.lengthComputable) { return; }
      setUploadProgress(100 * e.loaded / e.total);
    };
    xhr.onerror = function () { fail(OFFLINE); };
    xhr.ontimeout = function () { fail("The upload timed out. " + OFFLINE); };
    xhr.onload = function () {
      var data = null;
      try { data = JSON.parse(xhr.responseText); } catch (e) { data = null; }
      if (xhr.status === 202 && data && data.job_id) { onJobAccepted(data); }
      else { fail(errText({ status: xhr.status, data: data })); }
    };
    xhr.send(fd);
  }

  /* large files: one short request per piece, retried piece by piece */
  function startChunked() {
    var file = state.file;
    var init = new FormData();
    init.append("filename", file.name);
    init.append("size_bytes", String(file.size));
    init.append("target_class", $("target").value);
    init.append("language", state.lang);
    var uploadId = null, chunkSize = 0, total = 0;

    api("/api/analyze/chunked", { method: "POST", body: init, timeout: 30000 }).then(function (res) {
      if (!res.ok || !res.data || !res.data.upload_id) { throw new Error(errText(res)); }
      uploadId = res.data.upload_id;
      chunkSize = res.data.chunk_size;
      total = res.data.total_chunks;
      setLive("Uploading " + file.name + " in " + total + " pieces...");
      var index = 0;
      var complete = function () {
        setLive("All pieces received. The server is checking the video...");
        return api("/api/analyze/chunked/" + encodeURIComponent(uploadId) + "/complete", { method: "POST", timeout: 120000 }).then(function (res) {
          if (res.status === 202 && res.data && res.data.job_id) { return onJobAccepted(res.data); }
          fail(errText(res));
        }).catch(function () { fail(OFFLINE); });
      };
      var next = function () {
        if (index >= total) { return complete(); }
        var blob = file.slice(index * chunkSize, Math.min(file.size, (index + 1) * chunkSize));
        var attempt = 0;
        var put = function () {
          var ctl = new AbortController();
          var timer = setTimeout(function () { ctl.abort(); }, 90000);
          return fetch(state.apiUrl + "/api/analyze/chunked/" + encodeURIComponent(uploadId) + "/" + index, {
            method: "PUT", headers: authHeaders(), body: blob, signal: ctl.signal, mode: "cors"
          }).then(function (r) {
            clearTimeout(timer);
            return r.text().then(function (txt) {
              var data = null;
              try { data = JSON.parse(txt); } catch (e) { data = null; }
              if (!r.ok) { throw new Error(errText({ status: r.status, data: data })); }
              if (data && typeof data.received_bytes === "number") {
                setUploadProgress(100 * data.received_bytes / file.size, "piece " + (index + 1) + " of " + total);
              }
              index += 1;
              next();
            });
          }, function (err) {
            clearTimeout(timer);
            attempt += 1;
            if (attempt > CHUNK_RETRIES) { throw err; }
            setLive("Piece " + (index + 1) + " failed, retrying (" + attempt + " of " + CHUNK_RETRIES + ")...");
            return put();
          });
        };
        put().catch(function (err) {
          fail("Upload failed at piece " + (index + 1) + " of " + total + ": " + (err && err.message ? err.message : "connection lost") + ".");
        });
      };
      next();
    }).catch(function (err) {
      fail("The server refused the upload: " + (err && err.message ? err.message : "unknown error"));
    });
  }

  function fail(msg) {
    state.busy = false; clearTimeout(state.pollTimer); sessionStorage.removeItem(SS_JOB);
    var n = $("load-error"); n.textContent = msg; n.hidden = false;
    setLive("Stopped.");
    $("load-actions").hidden = false;
    updateAnalyze();
  }

  function poll(jobId) {
    clearTimeout(state.pollTimer);
    api("/api/jobs/" + encodeURIComponent(jobId), { timeout: 12000 }).then(function (res) {
      state.missed = 0;
      if (res.status === 404) { return fail("The backend no longer knows this job. The notebook session probably restarted; upload again."); }
      if (res.status === 401) { return fail("The access token was rejected. Fix it in settings, then upload again."); }
      if (!res.ok) { return fail(errText(res)); }
      var j = res.data;
      state.lastStages = j.stages;
      state.steps = buildSteps(j.stages);
      renderSteps();
      var running = (j.stages || []).filter(function (s) { return s.state === "running"; })[0];
      if (j.status === "queued") {
        setLive("Queued" + (j.queue_position ? " - position " + j.queue_position : "") + ".");
      } else if (j.status === "running") {
        setLive((running ? running.label : "Working") + " - " + Math.round(j.elapsed_sec) + " s elapsed.");
      }
      if (j.status === "completed") { return fetchResult(jobId); }
      if (j.status === "failed") { return fail((j.error && j.error.message) || "The analysis failed."); }
      state.pollTimer = setTimeout(function () { poll(jobId); }, 2500);
    }).catch(function () {
      state.missed += 1;
      setLive("Lost contact with the backend (attempt " + state.missed + "). Retrying...");
      if (state.missed >= 20) { return fail(OFFLINE); }
      state.pollTimer = setTimeout(function () { poll(jobId); }, 5000);
    });
  }

  function fetchResult(jobId) {
    api("/api/jobs/" + encodeURIComponent(jobId) + "/result", { timeout: 25000 }).then(function (res) {
      if (!res.ok) { return fail(errText(res)); }
      state.busy = false; sessionStorage.removeItem(SS_JOB);
      renderResult(res.data);
      show("result");
      $("description").focus();
    }).catch(function () { fail(OFFLINE); });
  }

  /* ---------- description screen ---------- */
  function section(title) { var s = el("section"); if (title) { s.appendChild(el("h3", title)); } return s; }
  function kv(dl, k, v) { dl.appendChild(el("dt", k)); dl.appendChild(el("dd", v == null || v === "" ? "n/a" : String(v))); }

  function renderResult(r) {
    $("description").textContent = r.final_description || "No description was produced.";
    $("description").setAttribute("dir", "auto");
    var root = $("result-extra"); clear(root);

    if (r.is_mock_inference || r.is_mock_vlm) {
      root.appendChild(el("p", "This result came from a test mock, not the real models.", "notice bad"));
    }
    var rec = r.reconciliation;
    if (rec) {
      var tone = rec.overall_certainty === "observed" ? "notice" : "notice warn";
      root.appendChild(el("p", "Evidence certainty: " + String(rec.overall_certainty || "").replace(/_/g, " ") +
        ". Final state of the object: " + String(rec.final_video_state || "").replace(/_/g, " ").toLowerCase() + "." +
        (rec.final_state_reason ? " Reason: " + rec.final_state_reason + "." : ""), tone));
    }

    var info = section("Summary"), dl = el("dl", null, "meta");
    kv(dl, "Target object", r.target_class);
    kv(dl, "First seen", fmtSec(r.first_seen_sec));
    kv(dl, "Last seen", fmtSec(r.last_seen_sec));
    kv(dl, "Processing time", fmtSec((r.diagnostics || {}).total_execution_sec));
    info.appendChild(dl); root.appendChild(info);

    var vlm = r.vlm || {};
    var vs = section("Visual understanding (Qwen2.5-VL)");
    if (vlm.is_valid_structured) {
      var d2 = el("dl", null, "meta");
      kv(d2, "Initial visible state", vlm.initial_visible_state);
      kv(d2, "Important interactions", vlm.important_interactions);
      kv(d2, "Movement", vlm.movement_summary);
      kv(d2, "Pickup or placement", vlm.pickup_or_placement_assessment);
      kv(d2, "Final visible state", vlm.last_visible_state);
      kv(d2, "Uncertain periods", vlm.uncertain_periods);
      vs.appendChild(d2);
      vs.appendChild(el("p", "These fields passed JSON and schema validation, but they are still model claims; the description above was checked against tracking and event evidence.", "muted small"));
    } else {
      vs.appendChild(el("p", "The model output did not pass structured validation (" + (vlm.valid_chunk_count || 0) + " of " + (vlm.total_chunk_count || 0) + " chunks valid), so its claims are not shown as facts. The description above rests on detection, tracking and events.", "notice warn"));
      if ((vlm.validation_errors || []).length) {
        var vu = el("ul");
        vlm.validation_errors.slice(0, 8).forEach(function (m) { vu.appendChild(el("li", m)); });
        vs.appendChild(vu);
      }
    }
    root.appendChild(vs);

    var ev = section("Temporal events"), evs = r.temporal_events || [];
    if (!evs.length) { ev.appendChild(el("p", "No temporal events were extracted.")); }
    else {
      var wrap = el("div", null, "table-wrap"), tb = el("table"), th = el("tr");
      ["Time", "Event", "Status", "Confidence", "Note"].forEach(function (h) { th.appendChild(el("th", h)); });
      tb.appendChild(th);
      evs.forEach(function (e) {
        var tr = el("tr");
        [fmtSec(e.timestamp_sec), String(e.event_type || "").replace(/_/g, " ").toLowerCase(),
         (e.uncertainty || "") + " / " + (e.event_status || ""), Math.round((e.confidence || 0) * 100) + "%",
         e.uncertainty_reason || ""].forEach(function (c) { tr.appendChild(el("td", c)); });
        tb.appendChild(tr);
      });
      wrap.appendChild(tb); ev.appendChild(wrap);
    }
    root.appendChild(ev);

    if (rec) {
      var rs = section("Evidence and uncertainty");
      [["Reconciled points", rec.reconciled_summary_points],
       ["Rejected model claims", rec.rejected_vlm_claims],
       ["Tracking vs visibility notes", rec.tracking_vs_visibility_notes]].forEach(function (p) {
        if (p[1] && p[1].length) {
          rs.appendChild(el("h4", p[0]));
          var u = el("ul");
          p[1].forEach(function (t) { u.appendChild(el("li", t)); });
          rs.appendChild(u);
        }
      });
      if ((rec.conflicts || []).length) {
        rs.appendChild(el("h4", "Conflicts between sources"));
        var u2 = el("ul");
        rec.conflicts.forEach(function (c) { u2.appendChild(el("li", c.conflict_type + ": " + c.description)); });
        rs.appendChild(u2);
      }
      rs.appendChild(el("p", "Timeline coverage: " + Math.round((rec.timeline_coverage_ratio || 0) * 100) + "%.", "muted small"));
      root.appendChild(rs);
    }
    if ((r.warnings || []).length) {
      var ws = section("Warnings"), wu = el("ul");
      r.warnings.forEach(function (t) { wu.appendChild(el("li", t)); });
      ws.appendChild(wu); root.appendChild(ws);
    }
    var dg = el("details");
    dg.appendChild(el("summary", "Diagnostics"));
    dg.appendChild(el("pre", JSON.stringify(r.diagnostics || {}, null, 2)));
    root.appendChild(dg);
  }

  /* ---------- wiring ---------- */
  function goToUpload() {
    if (!state.classes.length) { loadClasses(); }
    show("upload");
    updateAnalyze();
    if (state.reachable && state.ready) { setStatus($("upload-status"), "Ready. " + state.classes.length + " objects available.", ""); }
  }

  function init() {
    var drop = $("drop"), input = $("file");
    drop.addEventListener("click", function () { input.click(); });
    ["dragenter", "dragover"].forEach(function (n) {
      drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach(function (n) {
      drop.addEventListener(n, function (e) { e.preventDefault(); drop.classList.remove("over"); });
    });
    drop.addEventListener("drop", function (e) {
      var f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) { chooseFile(f); }
    });
    input.addEventListener("change", function () { chooseFile(input.files[0]); });
    $("target").addEventListener("change", updateAnalyze);
    $("analyze").addEventListener("click", startAnalysis);
    $("lang").addEventListener("change", function () {
      state.lang = $("lang").value; localStorage.setItem(LS_LANG, state.lang);
    });

    $("settings-form").addEventListener("submit", function (e) {
      e.preventDefault();
      var u = normUrl($("api-url").value);
      var t = $("api-token").value.trim();
      if (!/^https?:\/\//.test(u)) { setStatus($("settings-status"), "The API address must start with https://", "bad"); return; }
      if (!t) { setStatus($("settings-status"), "The access token is empty.", "bad"); return; }
      state.apiUrl = u; state.token = t;
      state.lang = $("lang").value; localStorage.setItem(LS_LANG, state.lang);
      localStorage.setItem(LS_URL, u); localStorage.setItem(LS_TOKEN, t);
      state.classes = [];
      var sel = $("target"); clear(sel); sel.appendChild(new Option("Loading objects...", "")); sel.disabled = true;
      setStatus($("settings-status"), "Checking the connection...", "");
      checkHealth().then(function (r) {
        if (r.reachable) { goToUpload(); }
      });
    });

    $("upload-settings").addEventListener("click", function () { show("settings"); });
    $("load-settings").addEventListener("click", function () { show("settings"); });
    $("result-settings").addEventListener("click", function () { show("settings"); });
    $("new-video").addEventListener("click", function () {
      state.file = null; state.fileOk = false; state.uploadPct = null; state.busy = false;
      $("file").value = ""; showFileError("");
      clear($("file-meta")); $("file-meta").hidden = true;
      $("target").value = "";
      goToUpload();
    });
    $("retry").addEventListener("click", function () {
      state.busy = false; state.uploadPct = null;
      goToUpload();
    });

    loadConfig().then(function () {
      return checkHealth();
    }).then(function () {
      var jid = sessionStorage.getItem(SS_JOB);
      if (jid && state.reachable) {
        state.busy = true; state.uploadPct = 100;
        state.steps = buildSteps(null); renderSteps();
        setLive("Reconnecting to the running job...");
        show("loading");
        poll(jid);
      }
    });
    setInterval(function () { if (!state.busy) { checkHealth(); } }, 20000);
    window.addEventListener("hashchange", function () {
      readFragment();
      state.apiUrl = normUrl(localStorage.getItem(LS_URL)) || location.origin;
      state.token = localStorage.getItem(LS_TOKEN) || "";
      $("api-url").value = state.apiUrl; $("api-token").value = state.token;
      state.classes = [];
      checkHealth();
    });
  }
  document.addEventListener("DOMContentLoaded", init);
})();
