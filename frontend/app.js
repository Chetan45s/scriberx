/* ScribeRx frontend – record → Whisper transcript → auto-filled, doctor-verified clinical note → Rx */
(() => {
  "use strict";

  // ---------------------------------------------------------------- state
  const S = {
    lines: [],            // {id, speaker, text, english, lang, pending}
    note: null,           // structured note (editable)
    verified: {},         // section -> bool
    edited: false,        // doctor edited form -> pause live autofill
    templates: {},
    template: localStorage.getItem("srx.template") || "neurology",
    customQ: JSON.parse(localStorage.getItem("srx.customQ") || "{}"),
    manualDone: {},
    speakerMode: "auto",
    recording: false, stream: null, recorder: null, audioCtx: null, analyser: null,
    queue: [], busy: false, startedAt: 0, timerId: null, demoTimer: null,
  };
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const uid = () => Math.random().toString(36).slice(2, 9);
  const toast = (msg, ms = 2600) => { const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), ms); };
  const api = async (path, opts = {}) => { const r = await fetch(path, opts); if (!r.ok) throw new Error((await r.text()) || r.statusText); return r.json(); };

  // ---------------------------------------------------------------- health
  async function pollHealth() {
    const el = $("#status"), txt = $("#statusText");
    try {
      const h = await api("/api/health");
      const w = h.whisper;
      if (w.loaded) { el.className = "status ok"; txt.textContent = `Whisper ${w.name} ready · ${w.device}${h.llm.available ? " · LLM " + h.llm.model : ""}`; }
      else { el.className = "status load"; txt.textContent = `Loading Whisper ${w.name} model (first run downloads it)…`; setTimeout(pollHealth, 3000); }
    } catch { el.className = "status err"; txt.textContent = "Backend offline"; setTimeout(pollHealth, 4000); }
  }

  // ---------------------------------------------------------------- checklist
  async function loadTemplates() {
    S.templates = await api("/api/templates");
    const sel = $("#template");
    sel.innerHTML = Object.entries(S.templates).map(([k, t]) => `<option value="${k}">${esc(t.name)}</option>`).join("");
    if (!S.templates[S.template]) S.template = Object.keys(S.templates)[0];
    sel.value = S.template;
    sel.onchange = () => { S.template = sel.value; localStorage.setItem("srx.template", S.template); S.manualDone = {}; renderChecklist(); };
    renderChecklist();
  }
  const questions = () => [...(S.templates[S.template]?.questions || []), ...(S.customQ[S.template] || []).map((q) => ({ ...q, custom: true }))];

  function renderChecklist() {
    const text = S.lines.map((l) => (l.english || l.text)).join(" ").toLowerCase();
    const qs = questions();
    let done = 0;
    const prev = renderChecklist._prev || {};
    const now = {};
    $("#checklist").innerHTML = qs.map((q, i) => {
      const auto = q.keywords.some((k) => text.includes(k.toLowerCase()));
      const isDone = S.manualDone[q.q] ?? auto;
      if (isDone) done++;
      now[q.q] = isDone;
      const flash = isDone && !prev[q.q] ? " flash" : "";
      return `<li class="${isDone ? "done" : ""}${flash}" data-q="${esc(q.q)}"><span class="box">${isDone ? "✓" : ""}</span><span class="txt">${esc(q.q)}</span>${q.custom ? `<button class="x" data-del="${i}" title="Remove">✕</button>` : ""}</li>`;
    }).join("");
    renderChecklist._prev = now;
    $("#checkCount").textContent = `${done}/${qs.length}`;
  }
  $("#checklist").addEventListener("click", (e) => {
    const del = e.target.closest("[data-del]");
    const li = e.target.closest("li");
    if (del) {
      const q = li.dataset.q;
      S.customQ[S.template] = (S.customQ[S.template] || []).filter((x) => x.q !== q);
      localStorage.setItem("srx.customQ", JSON.stringify(S.customQ));
      return renderChecklist();
    }
    if (li) { const q = li.dataset.q; S.manualDone[q] = !li.classList.contains("done"); renderChecklist(); }
  });
  function addQuestion() {
    const v = $("#newQ").value.trim(); if (!v) return;
    const kws = v.toLowerCase().replace(/[?.,]/g, "").split(/\s+/).filter((w) => w.length > 4).slice(0, 4);
    (S.customQ[S.template] ||= []).push({ q: v, keywords: kws.length ? kws : [v.toLowerCase()] });
    localStorage.setItem("srx.customQ", JSON.stringify(S.customQ));
    $("#newQ").value = ""; renderChecklist();
  }
  $("#addQBtn").onclick = addQuestion;
  $("#newQ").onkeydown = (e) => { if (e.key === "Enter") addQuestion(); };

  // ---------------------------------------------------------------- transcript
  const label = { doctor: "Doctor", patient: "Patient", unknown: "Speaker" };
  function renderTranscript() {
    renderTranscript.seen ||= new Set();
    const box = $("#transcript");
    $("#emptyState").classList.toggle("hidden", S.lines.length > 0);
    box.querySelectorAll(".line").forEach((n) => n.remove());
    const frag = document.createDocumentFragment();
    for (const l of S.lines) {
      const d = document.createElement("div");
      d.className = "line" + (l.pending ? " pending" : "") + (renderTranscript.seen.has(l.id) ? "" : " new");
      if (!l.pending) renderTranscript.seen.add(l.id);
      d.dataset.id = l.id;
      const showOrig = l.english && l.text && l.english !== l.text;
      d.innerHTML = `<span class="who ${l.speaker}" title="Click to change speaker">${label[l.speaker]}</span>
        <div class="bubble">${l.pending ? "Transcribing…" : esc(l.english || l.text)}
        ${showOrig ? `<div class="orig"><span class="lang">${esc(l.lang)}</span>${esc(l.text)}</div>` : ""}</div>`;
      frag.appendChild(d);
    }
    box.appendChild(frag);
    box.scrollTop = box.scrollHeight;
  }
  $("#transcript").addEventListener("click", (e) => {
    const who = e.target.closest(".who"); if (!who) return;
    const l = S.lines.find((x) => x.id === who.parentElement.dataset.id); if (!l) return;
    l.speaker = { doctor: "patient", patient: "unknown", unknown: "doctor" }[l.speaker];
    renderTranscript(); scheduleExtract();
  });
  $("#speakerMode").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    S.speakerMode = b.dataset.v;
    $("#speakerMode").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
  });
  function addLine(text, speaker = "unknown", english = "", lang = "en") {
    if (!text.trim()) return;
    S.lines.push({ id: uid(), speaker: S.speakerMode !== "auto" ? S.speakerMode : speaker, text: text.trim(), english: english.trim(), lang });
    renderTranscript(); renderChecklist(); scheduleExtract();
  }
  $("#manualLine").onkeydown = (e) => {
    if (e.key !== "Enter") return;
    let v = e.target.value.trim(); if (!v) return;
    let sp = "unknown";
    const m = v.match(/^(d|dr|doctor|p|pt|patient)\s*[:\-]\s*/i);
    if (m) { sp = /^d/i.test(m[1]) ? "doctor" : "patient"; v = v.slice(m[0].length); }
    else if (v.endsWith("?")) sp = "doctor";
    addLine(v, sp); e.target.value = "";
  };
  $("#clearBtn").onclick = () => {
    if (S.recording) return toast("Stop the recording first");
    clearInterval(S.demoTimer); S.visitId = undefined; S.lines = []; S.note = null; S.verified = {}; S.edited = false; S.manualDone = {};
    ["#pName", "#pAge", "#pGender"].forEach((s) => ($(s).value = ""));
    renderTranscript(); renderChecklist(); renderNote(); $("#summary").classList.add("hidden");
  };
  const transcriptText = () => S.lines.filter((l) => !l.pending).map((l) => `${l.speaker === "unknown" ? "" : label[l.speaker] + ": "}${l.english || l.text}`).join("\n");

  // ---------------------------------------------------------------- recording (chunked → Whisper)
  const CHUNK_MS = 10000;  // Whisper pads to 30s windows; ~10s chunks keep CPU transcription ahead of real time
  function pickMime() {
    for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
    return "";
  }
  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia) return toast("Microphone not available. Use http://localhost or HTTPS.", 4000);
    try {
      S.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
    } catch (e) { return toast("Microphone permission denied: " + e.message, 4000); }
    clearInterval(S.demoTimer);
    S.recording = true; S.startedAt = Date.now();
    $("#recBtn").classList.add("recording"); $("#recLabel").textContent = "End appointment";
    S.timerId = setInterval(tick, 500);
    startMeter();
    recordSegment();
  }
  function recordSegment() {
    if (!S.recording) return;
    const mime = pickMime();
    const rec = new MediaRecorder(S.stream, mime ? { mimeType: mime } : undefined);
    const parts = [];
    rec.ondataavailable = (e) => e.data.size && parts.push(e.data);
    rec.onstop = () => {
      const blob = new Blob(parts, { type: rec.mimeType || "audio/webm" });
      if (S.recording) recordSegment();          // immediately start the next segment
      enqueue(blob, S.speakerMode);
    };
    rec.start();
    S.recorder = rec;
    setTimeout(() => rec.state === "recording" && rec.stop(), CHUNK_MS);
  }
  async function stopRecording() {
    S.recording = false;
    if (S.recorder?.state === "recording") S.recorder.stop();
    S.stream?.getTracks().forEach((t) => t.stop());
    clearInterval(S.timerId); stopMeter();
    $("#recBtn").classList.remove("recording"); $("#recLabel").textContent = "Start appointment";
    toast("Appointment ended — finishing transcription and filling the note…");
    await waitQueue();
    await runExtract(true);
  }
  $("#recBtn").onclick = () => (S.recording ? stopRecording() : startRecording());
  function tick() { const s = Math.floor((Date.now() - S.startedAt) / 1000); $("#timer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; }

  function enqueue(blob, mode, filename = "chunk.webm") {
    const placeholder = { id: uid(), speaker: "unknown", text: "", pending: true };
    S.lines.push(placeholder); renderTranscript();
    S.queue.push({ blob, mode, placeholder, filename });
    pump();
  }
  async function pump() {
    if (S.busy) return;
    S.busy = true;
    while (S.queue.length) {
      $("#queueInfo").textContent = `Transcribing… (${S.queue.length} in queue)`;
      const job = S.queue.shift();
      try {
        const fd = new FormData();
        fd.append("file", job.blob, job.filename);
        fd.append("language", $("#language").value);
        fd.append("translate", "true");
        const done = S.lines.filter((l) => !l.pending);
        fd.append("prompt", done.slice(-3).map((l) => l.text).join(" "));
        const last = done.at(-1);
        if (last) { fd.append("prev_text", last.english || last.text); fd.append("prev_speaker", last.speaker); }
        const r = await api("/api/transcribe", { method: "POST", body: fd });
        const idx = S.lines.indexOf(job.placeholder);
        const newLines = (r.lines || []).map((l) => ({ id: uid(), speaker: job.mode !== "auto" ? job.mode : l.speaker, text: l.text, english: l.english, lang: r.language }));
        S.lines.splice(idx, 1, ...newLines);
        if (r.language && r.language !== "en" && newLines.length) $("#queueInfo").textContent = `Detected ${r.language.toUpperCase()} → translated`;
      } catch (e) {
        S.lines.splice(S.lines.indexOf(job.placeholder), 1);
        console.warn("transcribe failed", e);
      }
      renderTranscript(); renderChecklist(); scheduleExtract();
    }
    S.busy = false;
    $("#queueInfo").textContent = S.lines.length ? `${S.lines.length} lines` : "";
  }
  const waitQueue = () => new Promise((res) => { const c = () => (!S.busy && !S.queue.length ? res() : setTimeout(c, 300)); c(); });

  // mic level meter
  function startMeter() {
    try {
      S.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = S.audioCtx.createMediaStreamSource(S.stream);
      S.analyser = S.audioCtx.createAnalyser(); S.analyser.fftSize = 256; src.connect(S.analyser);
      const data = new Uint8Array(S.analyser.frequencyBinCount), cv = $("#meter"), ctx = cv.getContext("2d");
      const draw = () => {
        if (!S.analyser) return ctx.clearRect(0, 0, cv.width, cv.height);
        S.analyser.getByteFrequencyData(data);
        ctx.clearRect(0, 0, cv.width, cv.height);
        const bars = 14, w = cv.width / bars;
        for (let i = 0; i < bars; i++) {
          const v = data[i * 3] / 255, h = Math.max(2, v * cv.height);
          ctx.fillStyle = v > 0.6 ? "#d64545" : "#0f8b8d";
          ctx.fillRect(i * w + 1, (cv.height - h) / 2, w - 2, h);
        }
        requestAnimationFrame(draw);
      };
      draw();
    } catch { /* meter is cosmetic */ }
  }
  function stopMeter() { S.analyser = null; S.audioCtx?.close(); }

  // upload an audio file
  $("#audioFile").onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    toast(`Transcribing ${f.name} with Whisper…`, 4000);
    enqueue(f, S.speakerMode, f.name);
    e.target.value = "";
    await waitQueue(); await runExtract(true);
  };

  // demo: run the bundled audio recording through the real Whisper pipeline
  $("#demoAudioBtn").onclick = async () => {
    toast("Sending 3-min demo recording to Whisper… (~1 min on CPU)", 5000);
    const blob = await (await fetch("/api/samples/audio")).blob();
    enqueue(blob, "auto", "demo.ogg");
    await waitQueue(); await runExtract(true);
    toast("Done — review the pre-filled note");
  };

  // demo: stream a sample consultation as if it were live
  $("#demoBtn").onclick = async () => {
    const samples = await api("/api/samples");
    if (!samples.length) return toast("No samples found");
    const lines = samples[0].transcript.split("\n").filter(Boolean);
    let i = 0;
    toast("Demo: simulating a live neurology consultation");
    S.startedAt = Date.now(); clearInterval(S.timerId); S.timerId = setInterval(tick, 500);
    S.demoTimer = setInterval(async () => {
      if (i >= lines.length) { clearInterval(S.demoTimer); clearInterval(S.timerId); await runExtract(true); toast("Consultation complete — review the pre-filled note"); return; }
      const m = lines[i++].match(/^(Doctor|Patient)\s*:\s*(.*)$/i);
      if (m) addLine(m[2], m[1].toLowerCase());
    }, 900);
  };

  // ---------------------------------------------------------------- extraction
  let extractTimer = null;
  function scheduleExtract() { clearTimeout(extractTimer); extractTimer = setTimeout(() => runExtract(false), 1200); }
  $("#extractBtn").onclick = () => { S.edited = false; runExtract(true); };

  async function runExtract(final) {
    const t = transcriptText();
    if (!t.trim()) return;
    if (S.edited && !final) return;                 // don't overwrite doctor's edits during live fill
    if (S.edited && final && !confirm("Re-extract will replace your edits in the form. Continue?")) return;
    try {
      const note = await api("/api/extract", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ transcript: t, use_llm: final }) });
      const prev = S.note;
      S.note = note; S.edited = false;
      // patient bar
      if (note.patient.name && !$("#pName").value) $("#pName").value = note.patient.name;
      if (note.patient.age && !$("#pAge").value) $("#pAge").value = note.patient.age;
      if (note.patient.gender && !$("#pGender").value) $("#pGender").value = note.patient.gender;
      renderNote(prev);
    } catch (e) { console.warn(e); toast("Extraction failed: " + e.message); }
  }

  // ---------------------------------------------------------------- note form
  const SECTIONS = [
    { key: "chief_complaints", title: "Chief complaints", type: "rows", cols: [["symptom", "Complaint", "2fr"], ["duration", "Duration", "1fr"]] },
    { key: "history_of_present_illness", title: "History of present illness", type: "text" },
    { key: "negative_findings", title: "Pertinent negatives", type: "chips", field: "symptom" },
    { key: "past_medical_history", title: "Past medical history", type: "rows", cols: [["item", "Condition", "1fr"]] },
    { key: "family_history", title: "Family history", type: "rows", cols: [["item", "Family history", "1fr"]] },
    { key: "social_history", title: "Personal / social history", type: "rows", cols: [["item", "Habit", "0.7fr"], ["detail", "Detail", "2fr"]] },
    { key: "allergies", title: "Allergies", type: "rows", cols: [["item", "Allergy", "1fr"]] },
    { key: "current_medications", title: "Current medications", type: "rows", cols: [["drug", "Drug", "1fr"], ["detail", "Detail", "1.6fr"]] },
    { key: "vitals", title: "Vitals", type: "vitals" },
    { key: "examination", title: "Examination findings", type: "rows", cols: [["finding", "Finding", "1fr"]] },
    { key: "diagnosis", title: "Diagnosis", type: "rows", cols: [["diagnosis", "Diagnosis", "2fr"], ["type", "Type", "1fr", ["Primary", "Provisional", "Ruled out / differential"]]] },
    { key: "prescription", title: "Prescription (Rx)", type: "rows", cols: [["drug", "Drug", "1.3fr"], ["dose", "Dose", ".8fr"], ["frequency", "Frequency", "1.3fr"], ["duration", "Duration", ".8fr"], ["timing", "Food", ".8fr", ["", "After food", "Before food", "With food"]], ["notes", "Notes", "1fr"]] },
    { key: "investigations", title: "Investigations", type: "rows", cols: [["test", "Test", "1fr"]] },
    { key: "advice", title: "Advice", type: "rows", cols: [["advice", "Advice", "1fr"]] },
    { key: "follow_up", title: "Follow-up", type: "follow" },
  ];
  const VITALS = [["blood_pressure", "BP"], ["pulse", "Pulse"], ["temperature", "Temp"], ["spo2", "SpO₂"], ["respiratory_rate", "Resp. rate"], ["weight", "Weight"], ["height", "Height"], ["blood_sugar", "Blood sugar"]];

  function emptyNote() {
    return { patient: {}, chief_complaints: [], history_of_present_illness: "", negative_findings: [], past_medical_history: [], family_history: [], social_history: [], allergies: [], current_medications: [], vitals: { values: Object.fromEntries(VITALS.map(([k]) => [k, ""])), evidence: {} }, examination: [], diagnosis: [], prescription: [], investigations: [], advice: [], follow_up: { when: "", evidence: "" } };
  }
  const evBtn = (ev) => ev ? `<button type="button" class="icon ev" data-ev="${esc("Heard: “" + ev + "”")}" tabindex="-1">ⓘ</button>` : `<span style="width:22px"></span>`;
  const sig = (v) => JSON.stringify(v ?? "");

  function renderNote(prev) {
    const n = S.note || emptyNote();
    $("#engine").textContent = S.note ? `· extracted by ${n.engine}` : "";
    if (S.note?.summary) { $("#summary").innerHTML = `<b>AI summary:</b> ${esc(n.summary)}`; $("#summary").classList.remove("hidden"); }
    $("#pausedPill").classList.toggle("hidden", !S.edited);
    const form = $("#noteForm");
    const scroll = form.scrollTop;
    form.innerHTML = SECTIONS.map((sec) => {
      const v = n[sec.key];
      const count = Array.isArray(v) ? `<span class="count">(${v.length})</span>` : "";
      const changed = prev && sig(prev[sec.key]) !== sig(v) ? " updated" : "";
      return `<div class="sec${S.verified[sec.key] ? " verified" : ""}${changed}" data-sec="${sec.key}">
        <div class="sec-h"><h4>${esc(sec.title)} ${count}</h4>
          <label class="verify"><input type="checkbox" data-verify="${sec.key}" ${S.verified[sec.key] ? "checked" : ""}/> Verified</label></div>
        <div class="sec-b">${renderBody(sec, v)}</div></div>`;
    }).join("");
    form.scrollTop = scroll;
    updateVerifyInfo();
  }

  function renderBody(sec, v) {
    if (sec.type === "text") return `<textarea data-k="${sec.key}" rows="3" placeholder="Narrative will appear here…">${esc(v)}</textarea>`;
    if (sec.type === "follow") return `<div class="r" style="grid-template-columns:1fr 22px"><input data-k="follow_up.when" value="${esc(v.when)}" placeholder="e.g. After 4 weeks"/>${evBtn(v.evidence)}</div>`;
    if (sec.type === "vitals") return `<div class="vitals">${VITALS.map(([k, l]) => `<div><label>${l} ${v.evidence?.[k] ? `<span class="ev icon" data-ev="${esc("Heard: “" + v.evidence[k] + "”")}">ⓘ</span>` : ""}</label><input data-k="vitals.values.${k}" value="${esc(v.values[k])}" placeholder="–"/></div>`).join("")}</div>`;
    if (sec.type === "chips") return `<div class="chips">${v.length ? v.map((c, i) => `<span class="chip" title="${esc(c.evidence)}">No ${esc(c[sec.field].toLowerCase())}<button type="button" data-delrow="${sec.key}.${i}">✕</button></span>`).join("") : `<span class="empty-sec">None captured</span>`}</div>`;
    // rows
    const grid = sec.cols.map((c) => c[2]).join(" ") + " 22px 22px";
    const hdr = `<div class="r colhdr" style="grid-template-columns:${grid}">${sec.cols.map((c) => `<span>${c[1]}</span>`).join("")}<span></span><span></span></div>`;
    const rows = v.map((item, i) => `<div class="r${item.source === "llm" ? " llm" : ""}" style="grid-template-columns:${grid}">
      ${sec.cols.map(([f, , , opts]) => opts
        ? `<select data-k="${sec.key}.${i}.${f}">${[...new Set([...opts, item[f] || ""])].map((o) => `<option ${o === (item[f] || "") ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`
        : `<input data-k="${sec.key}.${i}.${f}" value="${esc(item[f])}"/>`).join("")}
      ${evBtn(item.evidence)}<button type="button" class="icon" data-delrow="${sec.key}.${i}" title="Remove">✕</button></div>`).join("");
    return `<div class="rows">${v.length ? hdr + rows : `<span class="empty-sec">Nothing captured yet</span>`}</div><button type="button" class="addrow" data-addrow="${sec.key}">+ Add</button>`;
  }

  function setPath(obj, path, val) {
    const ks = path.split("."); let o = obj;
    for (let i = 0; i < ks.length - 1; i++) o = o[ks[i]];
    o[ks.at(-1)] = val;
  }
  function markEdited() { if (!S.edited) { S.edited = true; $("#pausedPill").classList.remove("hidden"); } }
  $("#noteForm").addEventListener("input", (e) => {
    const k = e.target.dataset.k; if (!k) return;
    if (!S.note) S.note = emptyNote();
    setPath(S.note, k, e.target.value); markEdited();
  });
  $("#noteForm").addEventListener("change", (e) => {
    const sec = e.target.dataset.verify;
    if (sec) { S.verified[sec] = e.target.checked; e.target.closest(".sec").classList.toggle("verified", e.target.checked); updateVerifyInfo(); }
  });
  $("#noteForm").addEventListener("click", (e) => {
    const del = e.target.closest("[data-delrow]"), add = e.target.closest("[data-addrow]");
    if (!S.note) S.note = emptyNote();
    if (del) { const [k, i] = del.dataset.delrow.split("."); S.note[k].splice(+i, 1); markEdited(); renderNote(); }
    if (add) {
      const k = add.dataset.addrow, sec = SECTIONS.find((s) => s.key === k);
      S.note[k].push(Object.fromEntries(sec.cols.map(([f]) => [f, ""]))); markEdited(); renderNote();
      const inputs = $(`[data-sec="${k}"]`).querySelectorAll("input"); inputs[inputs.length - sec.cols.length]?.focus();
    }
  });
  function updateVerifyInfo() {
    const done = SECTIONS.filter((s) => S.verified[s.key]).length;
    $("#verifyInfo").textContent = done === SECTIONS.length ? "All sections verified ✓" : `${done}/${SECTIONS.length} sections verified`;
    $("#rxBtn").disabled = !S.note || done < SECTIONS.length;
    $("#rxBtn").title = $("#rxBtn").disabled ? "Verify every section first" : "";
  }
  $("#verifyAllBtn").onclick = () => { if (!S.note) return toast("Nothing to verify yet"); SECTIONS.forEach((s) => (S.verified[s.key] = true)); renderNote(); };

  // ---------------------------------------------------------------- save + Rx
  function collectVisit() {
    const n = S.note || emptyNote();
    n.patient = { ...n.patient, name: $("#pName").value, age: $("#pAge").value, gender: $("#pGender").value };
    return { note: n, transcript: S.lines.filter((l) => !l.pending).map(({ speaker, text, english, lang }) => ({ speaker, text, english, lang })), template: S.template, verified: S.verified };
  }
  $("#saveBtn").onclick = async () => {
    if (!S.note) return toast("Nothing to save yet");
    const r = await api("/api/visits", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...collectVisit(), id: S.visitId }) });
    S.visitId = r.id;
    toast(`Visit saved (${r.id}) — demo data is temporary`);
  };
  $("#rxBtn").onclick = async () => {
    const v = collectVisit(), n = v.note, p = n.patient;
    const list = (arr, f) => arr.length ? `<ul>${arr.map((x) => `<li>${esc(typeof f === "function" ? f(x) : x[f])}</li>`).join("")}</ul>` : `<p class="muted">—</p>`;
    const vit = VITALS.filter(([k]) => n.vitals.values[k]).map(([k, l]) => `${l}: ${esc(n.vitals.values[k])}`).join(" · ");
    $("#rx").innerHTML = `
      <div class="rx-head"><div><h2>ScribeRx Clinic</h2><div class="muted">Department of ${esc(S.templates[S.template]?.name.split("–")[0] || "Medicine")}</div></div>
        <div style="text-align:right"><b>Date:</b> ${new Date().toLocaleDateString()}<br/><span class="muted">Visit generated with AI scribe, verified by doctor</span></div></div>
      <div class="rx-pt"><span><b>Patient:</b> ${esc(p.name || "—")}</span><span><b>Age:</b> ${esc(p.age || "—")}</span><span><b>Gender:</b> ${esc(p.gender || "—")}</span></div>
      ${vit ? `<div><b>Vitals:</b> ${vit}</div>` : ""}
      <h4>Chief complaints</h4>${list(n.chief_complaints, (c) => c.symptom + (c.duration ? ` — ${c.duration}` : ""))}
      <h4>Diagnosis</h4>${list(n.diagnosis.filter((d) => !/ruled/i.test(d.type)), (d) => `${d.diagnosis} (${d.type})`)}
      <h4><span class="rx-symbol">℞</span></h4>
      ${n.prescription.length ? `<table><tr><th>#</th><th>Medicine</th><th>Dose</th><th>Frequency</th><th>Duration</th><th>Instructions</th></tr>
        ${n.prescription.map((r, i) => `<tr><td>${i + 1}</td><td><b>${esc(r.drug)}</b> ${esc(r.form || "")}</td><td>${esc(r.dose)}</td><td>${esc(r.frequency)}</td><td>${esc(r.duration)}</td><td>${esc([r.timing, r.notes].filter(Boolean).join("; "))}</td></tr>`).join("")}</table>` : `<p class="muted">No medicines</p>`}
      <h4>Investigations</h4>${list(n.investigations, "test")}
      <h4>Advice</h4>${list(n.advice, "advice")}
      <h4>Follow-up</h4><p>${esc(n.follow_up.when || "As needed")}</p>
      <div class="sign">______________________<br/>Doctor's signature</div>
      <div class="disclaimer">Draft generated by ScribeRx from the recorded consultation and reviewed/confirmed by the treating doctor.</div>`;
    $("#rxModal").classList.remove("hidden");
    try { await api("/api/visits", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...v, id: S.visitId, status: "rx_created" }) }).then((r) => (S.visitId = r.id)); } catch { /* non-blocking */ }
  };
  $("#closeRx").onclick = () => $("#rxModal").classList.add("hidden");
  $("#printBtn").onclick = () => window.print();

  // ---------------------------------------------------------------- init
  renderNote(); renderTranscript(); pollHealth();
  loadTemplates().catch(() => toast("Could not load templates"));
})();
