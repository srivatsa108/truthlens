"use strict";
// Everything from the server is written with textContent. Never build markup from text.

const $ = (id) => document.getElementById(id);
const MAX_FILES = 5;
let userKey = "";
let adminKey = "";
let thresholds = { low: 0.35, high: 0.65 };
let maxUploadMb = 250;
let busy = false;
let stop = null; // ends the request in flight
const EXTENSIONS = ["mp4", "mov", "webm", "jpg", "jpeg", "png", "webp"];
const IMAGE_EXTS = new Set(["jpg", "jpeg", "png", "webp"]);
const isImageName = (name) => IMAGE_EXTS.has((name.split(".").pop() || "").toLowerCase());

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (name === "text") node.textContent = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== false && value !== null && value !== undefined) node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

async function call(path, { method = "GET", body, json, key = userKey, blob = false } = {}) {
  const headers = {};
  if (key) headers["X-API-Key"] = key;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  let res;
  try {
    res = await fetch(path, { method, headers, body, signal: AbortSignal.timeout(60000) });
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const err = new Error(data.error?.message || `The server answered ${res.status}.`);
    err.status = res.status;
    throw err;
  }
  return blob ? res.blob() : res.json();
}

// XMLHttpRequest, because fetch cannot report how much of an upload has gone.
function send(path, { form, json, onSent }) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const fail = (message) => reject(new Error(message));
    xhr.open("POST", path);
    xhr.responseType = "json";
    let waiting; // counts only once the video has arrived, so a slow upload is not cut off
    if (userKey) xhr.setRequestHeader("X-API-Key", userKey);
    if (json) xhr.setRequestHeader("Content-Type", "application/json");
    xhr.upload.onprogress = (e) => e.lengthComputable && onSent(e.loaded / e.total);
    xhr.upload.onload = () => {
      onSent(1);
      waiting = setTimeout(() => {
        fail("No answer after 10 minutes. The server may be overloaded.");
        xhr.abort();
      }, 600000);
    };
    xhr.onloadend = () => clearTimeout(waiting);
    xhr.onerror = () => fail("The connection to the server dropped.");
    xhr.onabort = () => fail("Cancelled.");
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response) return resolve(xhr.response);
      if (xhr.status === 429) return fail("Too many requests just now. Wait a minute, then try again.");
      fail(xhr.response?.error?.message || `The server answered ${xhr.status}.`);
    };
    stop = () => xhr.abort();
    xhr.send(form || JSON.stringify(json));
  });
}

function save(blob, name) {
  const url = URL.createObjectURL(blob);
  el("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const pct = (x) => (x === null || x === undefined ? "n/a" : `${(x * 100).toFixed(1)}%`);
const whole = (x) => `${Math.round(x * 100)}%`;
const formatBytes = (bytes) => {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
};
const tone = (verdict) => ({ "likely real": "real", uncertain: "unsure", "likely AI": "ai" })[verdict] || "unsure";
const note = (text, kind = "") => el("p", { class: `note ${kind}`, text });
const list = (items) => el("ul", {}, ...items.map((t) => el("li", { text: t })));

function table(head, rows) {
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { text: h })))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c) => el("td", { text: String(c ?? "") })))))));
}

/* ---------- assistant: the lens, the narration and the voice ---------- */

const synth = window.speechSynthesis;
let speaking = localStorage.getItem("voice") === "on";

// Only voices that run on this device, so the text is never sent elsewhere.
const localVoice = () => synth?.getVoices().find((v) => v.localService && v.lang.startsWith("en"));

function say(text, aloud = false) {
  $("say").textContent = text;
  const voice = localVoice();
  if (!aloud || !speaking || !voice) return;
  synth.cancel();
  const line = new SpeechSynthesisUtterance(text);
  line.voice = voice;
  synth.speak(line);
}

function lens(state, big, small, share = 0) {
  $("lens").dataset.state = state;
  $("big").textContent = big;
  $("small").textContent = small;
  $("arc").style.strokeDashoffset = String(100 - share * 100);
  $("arc").style.opacity = share > 0 ? "1" : "0";
}

function showVoice() {
  $("voice").hidden = !localVoice();
  $("voice").textContent = speaking ? "Voice on" : "Voice off";
  $("voice").setAttribute("aria-pressed", String(speaking));
}

async function checkServer() {
  if (document.hidden) return;
  const status = $("link-status");
  let ok = false;
  try {
    ok = (await fetch("/health", { signal: AbortSignal.timeout(8000) })).ok;
  } catch { /* shown below */ }
  status.dataset.state = ok ? "ok" : "off";
  status.textContent = ok ? "Online" : "Server not answering";
}

/* ---------- check a video ---------- */

function problemWith(file) {
  if (!EXTENSIONS.includes(file.name.split(".").pop().toLowerCase())) return "not an mp4, mov, webm, jpg, png or webp file";
  if (file.size > maxUploadMb * 1024 * 1024) return `larger than ${maxUploadMb} MB`;
  return file.size ? "" : "empty";
}

function chosenFiles() {
  return [...$("files").files].filter((f) => !problemWith(f)).slice(0, MAX_FILES);
}

function fromLink() {
  return document.querySelector("input[name=source]:checked").value === "link";
}

function refreshForm() {
  const link = fromLink();
  $("from-link").hidden = !link;
  $("from-file").hidden = link;
  const ready = link ? /^https?:\/\/\S+$/i.test($("link").value.trim()) : chosenFiles().length > 0;
  $("go").disabled = busy || !ready;
}

let previewUrl = "";
function showChosen() {
  const all = [...$("files").files];
  const files = chosenFiles();
  const refused = all.filter(problemWith);
  const items = [
    ...files.map((f) => el("li", {}, el("span", { text: f.name }), el("span", { class: "file-meta", text: formatBytes(f.size) }))),
    ...refused.map((f) => el("li", { class: "warn" }, el("span", { text: `${f.name}: skipped, ${problemWith(f)}` }), el("span", { class: "file-meta", text: "skipped" }))),
  ];
  if (all.length - refused.length > MAX_FILES) {
    items.push(el("li", { class: "warn" }, el("span", { text: `Only the first ${MAX_FILES} are analysed.` })));
  }
  $("chosen-head").hidden = all.length === 0;
  $("chosen-count").textContent = files.length ? `${files.length} ready to analyse` : "No valid files selected";
  $("chosen").replaceChildren(...items);
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  if (!busy && files.length) say(`${files.length === 1 ? "File loaded" : `${files.length} files loaded`}. Press Analyse when you are ready.`);
  const single = files.length === 1 ? files[0] : null;
  previewUrl = single ? URL.createObjectURL(single) : "";
  const showImg = Boolean(single && isImageName(single.name));
  const showVid = Boolean(single && !isImageName(single.name));
  $("preview-img").hidden = !showImg;
  $("preview").hidden = !showVid;
  if (showImg) $("preview-img").src = previewUrl;
  else $("preview-img").removeAttribute("src");
  if (showVid) $("preview").src = previewUrl;
  else $("preview").removeAttribute("src");
  refreshForm();
}

async function analyse(event) {
  event.preventDefault();
  if (busy || $("go").disabled) return;
  const stability = $("stability").checked;
  const jobs = fromLink()
    ? [{ name: $("link").value.trim(), file: null }]
    : chosenFiles().map((file) => ({ name: file.name, file }));
  const done = [];
  const failed = [];
  let cancelled = false;
  let timer = 0;
  busy = true;
  refreshForm();
  synth?.cancel();
  $("out").replaceChildren();
  $("actions").replaceChildren(el("button", { type: "button", class: "quiet", text: "Cancel", onclick: () => { cancelled = true; stop?.(); } }));
  for (const [i, job] of jobs.entries()) {
    if (cancelled) break;
    const which = jobs.length > 1 ? ` (${i + 1} of ${jobs.length})` : "";
    const think = () => {
      if (timer) return;
      const since = Date.now();
      const tick = () => lens("think", `${Math.round((Date.now() - since) / 1000)} s`, "analysing");
      tick();
      timer = setInterval(tick, 1000);
      say(job.file ? `Received. Now studying the picture, the grain and the motion${which}.` : `Fetching the video and studying it${which}.`);
    };
    const onSent = (share) => {
      if (share >= 1) return think();
      lens("send", whole(share), "sending", share);
      say(`Sending ${job.name}${which}.`);
    };
    try {
      let res;
      if (job.file) {
        const form = new FormData();
        form.append("file", job.file);
        lens("send", "0%", "sending");
        res = await send(`/v1/analyze?stability=${stability}`, { form, onSent });
      } else {
        think();
        res = await send("/v1/analyze-url", { json: { url: job.name, stability }, onSent: () => {} });
      }
      done.push({ ...job, res });
    } catch (err) {
      if (!cancelled) failed.push(jobs.length > 1 ? `${job.name}: ${err.message}` : err.message);
    }
    clearInterval(timer);
    timer = 0;
  }
  busy = false;
  stop = null;
  refreshForm();
  $("actions").replaceChildren(...(failed.length || cancelled ? [el("button", { type: "button", text: "Try again", onclick: () => $("ask").requestSubmit() })] : []));
  showResults(done, failed);
  if (!done.length) {
    lens("error", cancelled ? "Stopped" : "Failed", cancelled ? "cancelled" : "no result");
    say(cancelled ? "Stopped. Nothing was scored." : "I could not analyse that. The reason is below.", !cancelled);
  }
}

function announce({ res }) {
  const name = { "likely real": "likely real", uncertain: "not sure", "likely AI": "likely AI generated" }[res.verdict] || res.verdict;
  lens(tone(res.verdict), whole(res.p_fake), "chance it is AI", res.p_fake);
  const caution = res.justification.reliability.outside_training ? " This looks unlike what I learned from, so treat it with care." : "";
  say(`My read: ${name}. ${whole(res.p_fake)} chance it is AI generated.${caution}`, true);
}

function showResults(done, failed) {
  const detail = el("div");
  const parts = failed.map((t) => note(t, "bad"));
  let rows = [];
  const pick = (i) => {
    rows.forEach((r, j) => r.setAttribute("aria-selected", String(i === j)));
    detail.replaceChildren(...result(done[i]));
    announce(done[i]);
  };
  if (done.length > 1) {
    rows = done.map((d, i) => el("tr", { class: "pick", tabindex: "0", onclick: () => pick(i), onkeydown: (e) => e.key === "Enter" && pick(i) },
      el("td", { text: d.name }),
      el("td", {}, el("span", { class: `pill ${tone(d.res.verdict)}`, text: d.res.verdict })),
      el("td", { text: `${whole(d.res.p_fake)} AI` })));
    parts.push(el("div", { class: "scroll" }, el("table", {},
      el("thead", {}, el("tr", {}, el("th", { text: "File" }), el("th", { text: "Verdict" }), el("th", { text: "Score" }))),
      el("tbody", {}, ...rows))));
  }
  $("out").replaceChildren(...parts, detail);
  if (done.length) pick(0);
}

function rail(p, [lo, hi]) {
  const band = el("i", { class: "band" });
  const needle = el("i", { class: "needle" });
  band.style.left = `${lo * 100}%`;
  band.style.width = `${Math.max(hi - lo, 0.005) * 100}%`;
  needle.style.left = "50%";
  requestAnimationFrame(() => requestAnimationFrame(() => (needle.style.left = `${p * 100}%`)));
  const zone = el("i", { class: "zone" });
  zone.style.left = `${thresholds.low * 100}%`;
  zone.style.width = `${(thresholds.high - thresholds.low) * 100}%`;
  return [
    el("div", { class: "rail", role: "img", "aria-label": `Score ${whole(p)} AI, range ${whole(lo)} to ${whole(hi)}` }, zone, band, needle),
    el("div", { class: "ends" }, el("span", { text: "0% AI, real" }), el("span", { text: "not sure" }), el("span", { text: "100% AI" })),
  ];
}

function result({ name, file, res }) {
  const j = res.justification;
  const band = res.confidence_band;
  const reliability = j.reliability;
  const title = { "likely real": "Likely real", uncertain: "Not sure", "likely AI": "Likely AI" }[res.verdict] || res.verdict;
  const out = [
    el("div", { class: "verdict-card" },
      el("p", { class: "verdict-file", text: res.media_type === "image" ? `Still image · ${name}` : name }),
      el("div", { class: "verdict-head" },
        el("h2", { class: `verdict ${tone(res.verdict)}`, text: title }),
        el("span", { class: `pill ${tone(res.verdict)}`, text: `${whole(res.p_fake)} AI chance` })),
      el("p", { class: "verdict-range", text: `Plausible range ${whole(band[0])} to ${whole(band[1])} chance of AI.` }),
      ...rail(res.p_fake, band)),
  ];
  if (res.provenance?.ai_declared) out.push(note(`The file declares itself AI-generated in its Content Credentials (signature: ${res.provenance.credentials.state}).`, "bad"));
  if (reliability.outside_training) out.push(note(reliability.novelty_note));
  out.push(...reliability.quality_warnings.map((w) => note(w)));
  out.push(el("div", { class: "row" },
    el("button", { type: "button", text: "Download report", onclick: () => save(new Blob([res.report_html], { type: "text/html" }), "truthlens_report.html") })));
  if (j.frame_scores?.length) out.push(...frameBars(j));
  if (j.frames?.length) out.push(...frameStrip(j.frames));
  out.push(
    fold("Why this result", list(j.reasoning?.length ? j.reasoning : j.evidence_for.map((e) => e.sentence)), el("p", { text: j.counterfactual })),
    fold("How far to trust it", ...trust(reliability, j.band_note)),
    fold("Video and sampling", facts(j.video_info || {}, j.sampling || {})),
    fold("Checks run", table(["Result", "Check", "Detail"], (j.verification || []).map((c) => [c.ok ? "OK" : "Check", c.check, c.detail]))),
    fold("What the file says about itself", ...provenance(res.provenance)),
    fold("About the model", ...model(j.model_level)),
    feedback(res, file),
  );
  return out;
}

const fold = (title, ...body) => el("details", {}, el("summary", { text: title }), ...body);

// Cut to tenths, not rounded: the server's captions do the same.
const clock = (s) => {
  const tenths = Math.floor(s * 10 + 1e-6);
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
};

function frameBars(j) {
  const times = j.frame_times || [];
  const perPart = 8;
  const bars = j.frame_scores.map((s, i) => {
    const cls = [s >= 0.5 ? "high" : "", i && i % perPart === 0 ? "part" : ""].join(" ").trim();
    const bar = el("i", { class: cls, title: `${clock(times[i] ?? 0)}: ${whole(s)} AI` });
    bar.style.height = `${Math.max(s, 0.02) * 100}%`;
    return bar;
  });
  return [el("h3", { text: "Running score through each sampled part" }), el("div", { class: "bars" }, ...bars),
    el("small", { text: "Each group is one 2 second part, in order through the video. A bar is the score after that frame and the ones before it in its group. Taller leans AI; the dashed line is 50%." })];
}

function frameStrip(frames) {
  const image = (b64, alt) => el("img", { src: `data:image/jpeg;base64,${b64}`, alt });
  return [el("h3", { text: "What the model looked at most" }),
    el("div", { class: "strip" }, ...frames.map((f) => el("figure", {},
      image(f.thumb, `Frame at ${clock(f.time_s)}`),
      f.cam_thumb ? image(f.cam_thumb, `Heat map at ${clock(f.time_s)}`) : null,
      el("figcaption", { text: f.reason })))),
    el("small", { text: "These come from the parts that leaned most toward the answer. In the heat maps, warm areas moved the score most. This is where the model looked, not proof of where a video was edited." })];
}

function trust(r, bandNote) {
  const out = [el("p", { text: r.calibration_statement }), el("p", { text: bandNote })];
  if (r.stability) {
    out.push(note(r.stability.note, r.stability.stable ? "good" : "bad"),
      table(["Altered copy", "AI score", "Verdict"], r.stability.variants.map((v) => [v.name, whole(v.p_fake), v.verdict])));
  }
  return out;
}

function facts(info, sampling) {
  const rows = [
    ["Duration", info.duration_s !== undefined ? `${info.duration_s.toFixed(1)} s` : null],
    ["Frame rate", info.fps !== undefined ? `${info.fps.toFixed(1)} fps` : null],
    ["Resolution", info.width ? `${info.width} x ${info.height}` : null],
    ["Codec", info.codec],
    ["Audio", info.n_audio_streams === undefined ? null : info.n_audio_streams ? "present, not used by the model" : "none"],
    ["Windows examined", sampling.windows],
    ["Seconds examined", sampling.seconds_examined],
    ["Frames sampled", sampling.frames_sampled],
    ["Sampled at (seconds)", sampling.timestamps_s?.map((t) => +t.toFixed(2)).join(", ")],
  ];
  return table(["Fact", "Value"], rows.filter((r) => r[1] !== null && r[1] !== undefined && r[1] !== ""));
}

function provenance(p) {
  if (!p) return [el("p", { text: "Nothing was read from the file." })];
  const c = p.credentials;
  const out = [el("p", { text: c
    ? `Content Credentials (C2PA): made with ${c.made_with}, signed by ${c.signed_by}. Signature: ${c.state}.`
    : "Content Credentials (C2PA): none found. Most videos have none and re-uploading usually removes them, so this says nothing either way." })];
  const tags = Object.entries(p.tags || {});
  if (tags.length) out.push(table(["Tag", "Value"], tags), el("small", { text: "Tags are plain text that anyone can change." }));
  return out;
}

function model(m) {
  return [el("p", { text: `${m.model_name} ${m.version}. Test ROC-AUC ${m.cv_auc.toFixed(2)} (95% interval ${m.cv_auc_ci[0].toFixed(2)} to ${m.cv_auc_ci[1].toFixed(2)}).` }),
    el("p", { text: m.reason }), el("h3", { text: "Known limits" }), list(m.limitations)];
}

function feedback(res, file) {
  const box = fold("Was this right? Tell us");
  const id = `fb${Math.random().toString(36).slice(2)}`;
  const choices = [["real", "Real"], ["ai", "AI-generated"], ["unsure", "Not sure"]].map(([value, label]) =>
    el("label", {}, el("input", { type: "radio", name: id, value }), ` ${label}`));
  const consent = file ? el("input", { type: "checkbox" }) : null;
  const status = el("p", { role: "status" });
  const form = el("form", { onsubmit: async (e) => {
    e.preventDefault();
    const answer = form.querySelector(`input[name=${id}]:checked`)?.value;
    if (!answer) return void (status.textContent = "Choose an answer first.");
    const data = new FormData();
    data.append("answer", answer);
    data.append("verdict", res.verdict);
    data.append("p_fake", res.p_fake.toFixed(4));
    data.append("model", res.justification.model_level.version);
    data.append("consent", String(Boolean(consent?.checked)));
    if (consent?.checked) data.append("file", file);
    try {
      await call("/v1/feedback", { method: "POST", body: data });
      form.replaceChildren(el("p", { text: "Thank you. Your answer was saved." }));
    } catch (err) {
      status.textContent = err.message;
    }
  } },
    el("fieldset", {}, el("legend", { text: "What is this video really?" }), ...choices),
    consent ? el("p", {}, el("label", { class: "tick" }, consent, "You may keep a copy of this video to improve the model")) : null,
    el("p", { class: "muted", text: "Without that box ticked, only your answer and the score are stored." }),
    el("button", { text: "Send answer" }), status);
  box.append(form);
  return box;
}

/* ---------- accuracy ---------- */

const TITLES = {
  validation: "Held back from training",
  new_videos: "New videos, generators it has seen",
  unseen_generators: "Generators it has never seen",
  newest_generators: "The newest generators",
  other_collection: "A different video collection",
  supplied: "Your own videos",
};
// "AI" is the positive class throughout.
const GROUPS = [
  ["Mistakes at the 50% cut-off", [
    ["accuracy", "Accuracy", "Share of all videos called correctly. Higher is better."],
    ["precision", "Precision", "When it says AI, how often that is true."],
    ["recall", "Recall", "Share of AI videos it catches."],
    ["specificity", "Specificity", "Share of real videos it correctly leaves alone."],
    ["false_positive_rate", "False positive rate", "Real videos wrongly called AI. The harmful mistake. Lower is better."],
    ["false_negative_rate", "False negative rate", "AI videos that slip through. Lower is better."],
    ["f1", "F1", "One number balancing precision and recall."],
    ["balanced_accuracy", "Balanced accuracy", "Average of recall and specificity."],
    ["mcc", "MCC", "1 is perfect, 0 is guessing, below 0 is worse than guessing."],
  ]],
  ["Ranking, whatever the cut-off", [
    ["auc", "ROC-AUC", "Chance a random AI video scores above a random real one. 50% is a coin toss."],
    ["pr_auc", "PR-AUC", "How well precision holds while catching more AI videos."],
    ["eer", "Equal error rate", "Error rate where both mistakes are equally common. Lower is better."],
  ]],
  ["Can the percentage be trusted?", [
    ["brier", "Brier score", "Gap between score and truth. Always saying 50% gets 0.25. Lower is better."],
    ["log_loss", "Log loss", "Punishes confident wrong answers. Always saying 50% gets 0.69. Lower is better."],
  ]],
  ["The not-sure zone", [
    ["decided_share", "Decided share", "How often it commits to real or AI."],
    ["decided_accuracy", "Decided accuracy", "How often it is right when it commits."],
  ]],
];
const PLAIN = new Set(["mcc", "brier", "log_loss"]);

function matrix(title, counts, columns) {
  const rows = counts.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return el("tr", {}, el("th", { text: i ? "Truly AI" : "Truly real" }), ...row.map((n) => {
      const cell = el("td", { text: String(n) });
      cell.style.setProperty("--share", `${Math.round((n / total) * 45)}%`);
      return cell;
    }));
  });
  return [el("h3", { text: title }), el("div", { class: "scroll" }, el("table", { class: "matrix" },
    el("thead", {}, el("tr", {}, el("th"), ...columns.map((c) => el("th", { text: c })))), el("tbody", {}, ...rows)))];
}

function scores(r) {
  const out = [el("p", { class: "muted", text: `${r.n} videos.${r.note ? ` ${r.note}.` : ""}` }),
    el("div", { class: "matrix-grid" },
      el("div", {}, ...matrix("Confusion matrix, cut-off 50%", r.confusion, ["Called real", "Called AI"])),
      el("div", {}, ...matrix("With the not-sure zone", r.verdicts, ["Real", "Not sure", "AI"])))];
  for (const [title, group] of GROUPS) {
    out.push(el("h3", { text: title }), el("dl", { class: "figures" }, ...group.map(([key, label, meaning]) => {
      const v = r[key];
      const shown = v === null || v === undefined ? "n/a" : PLAIN.has(key) ? v.toFixed(3) : pct(v);
      return el("div", {}, el("dt", { text: label }), el("dd", { text: shown }), el("dd", { class: "why", text: meaning }));
    })));
  }
  out.push(el("h3", { text: "By source" }), table(["Source", "Videos", "Called correctly"],
    Object.entries(r.sources).map(([name, v]) => [name, v.n, pct(v.correct)])));
  return out;
}

async function loadAccuracy() {
  const box = $("accuracy");
  let data;
  try {
    data = await call("/v1/accuracy");
  } catch (err) {
    box.replaceChildren(note(err.message, "bad"));
    return;
  }
  const body = el("div");
  const names = Object.keys(data.results);
  const select = el("select", { id: "testset", onchange: () => body.replaceChildren(...scores(data.results[select.value])) },
    ...names.map((n) => el("option", { value: n, text: TITLES[n] || n })));
  box.replaceChildren(
    el("p", { text: `Trained from random weights on ${data.train_videos} videos. Each set below was kept out of training. It does much worse on video unlike what it learned from, so read the set closest to yours.` }),
    el("div", { class: "row" }, el("label", { for: "testset", text: "Test set" }), select), body);
  body.replaceChildren(...scores(data.results[names[0]]));
}

/* ---------- admin ---------- */

const admin = (path, opts = {}) => call(path, { ...opts, key: adminKey });

async function loadAdmin() {
  const box = $("admin");
  $("adminsign").hidden = Boolean(adminKey);
  if (!adminKey) return void box.replaceChildren();
  const [folders, models, config] = await Promise.all([admin("/v1/folders"), admin("/v1/models"), admin("/v1/config")]);
  const out = el("div", { role: "status" });
  const say = (node) => out.replaceChildren(node);
  const act = (work) => async () => {
    try {
      await work();
    } catch (err) {
      say(note(err.message, "bad"));
    }
  };
  const button = (text, work, cls = "") => el("button", { type: "button", class: cls, text, onclick: act(work) });

  const usable = folders.filter((f) => f.name === "testdata" || f.name === "sample");
  const folder = el("select", { id: "folder" }, ...usable.map((f) => el("option", { value: f.name, text: `${f.name} (${f.n_videos} videos)` })));
  const job = el("div");
  const version = el("select", { id: "version" }, ...models.versions.map((v) => el("option", { value: v.version, text: `${v.version} ${v.model_name}`, selected: v.version === models.current })));
  const phrase = el("input", { type: "text", id: "phrase", autocomplete: "off" });

  box.replaceChildren(
    el("div", { class: "row" }, button("Sign out", async () => { adminKey = ""; await loadAdmin(); }, "quiet")),
    el("section", { class: "hud admin-card" },
      el("h2", { text: "Score a folder of videos" }),
      el("div", { class: "row" }, el("label", { for: "folder", text: "Folder" }), folder, button("Run batch", () => runBatch(folder.value, job))),
      job),
    el("section", { class: "hud admin-card" },
      el("h2", { text: "Models" }),
      el("p", { class: "muted", text: `Live version: ${models.current || "none"}` }),
      table(["Version", "Model", "Created", "AUC"], models.versions.map((v) => [v.version, v.model_name, v.created, v.metrics.nested_auc.point.toFixed(3)])),
      el("div", { class: "row" }, el("label", { for: "version", text: "Version" }), version,
        button("Verify", async () => {
          const r = await admin("/v1/models/verify", { method: "POST", json: { version: version.value } });
          say(table(["Check", "Result"], r.checks.map((c) => [c.check || c.name, c.ok ? "OK" : "Failed"])));
        }, "quiet"),
        button("Make live", async () => {
          await admin("/v1/models/promote", { method: "POST", json: { version: version.value } });
          await loadAdmin();
        }),
        button("Roll back", async () => {
          await admin("/v1/models/rollback", { method: "POST" });
          await loadAdmin();
        }, "quiet"))),
    el("section", { class: "hud admin-card" },
      el("h2", { text: "Freeze" }),
      el("p", { class: "muted", text: config.frozen ? "The model is frozen." : "The model is not frozen." }),
      el("div", { class: "row" },
        button("Freeze", async () => { await admin("/v1/freeze", { method: "POST", json: { frozen: true } }); await loadAdmin(); }, "quiet"),
        el("label", { for: "phrase", text: "To unfreeze, type UNFREEZE MODEL" }), phrase,
        button("Unfreeze", async () => { await admin("/v1/freeze", { method: "POST", json: { frozen: false, phrase: phrase.value } }); await loadAdmin(); }, "quiet"))),
    out,
    fold("Configuration", el("pre", { text: JSON.stringify(config.config, null, 2) })),
    fold("Audit log", el("pre", { text: models.audit.map((a) => JSON.stringify(a)).join("\n") })),
  );
}

async function runBatch(folder, box) {
  const { job_id: id } = await admin("/v1/jobs/batch", { method: "POST", json: { params: { folder } } });
  const bar = el("progress", { max: "1", value: "0" });
  const line = el("p");
  const cancel = el("button", { type: "button", class: "quiet", text: "Cancel", onclick: () => admin(`/v1/jobs/${id}`, { method: "DELETE" }).catch((e) => (line.textContent = e.message)) });
  box.replaceChildren(bar, line, cancel);
  let job;
  do {
    await new Promise((r) => setTimeout(r, 2000));
    job = await admin(`/v1/jobs/${id}`);
    bar.value = job.progress;
    line.textContent = `${job.status}: ${job.message}`;
  } while (!["done", "failed", "cancelled"].includes(job.status) && box.isConnected);
  cancel.remove();
  if (job.status === "failed") box.append(note(job.error || "The job failed.", "bad"));
  if (job.status !== "done") return;
  const r = job.result;
  box.append(
    note(r.valid ? `predictions.csv passed validation: ${r.n} rows.` : `Validation failed: ${r.problems.join("; ")}`, r.valid ? "good" : "bad"),
    el("p", { text: `Scores from ${r.spread.min.toFixed(3)} to ${r.spread.max.toFixed(3)}. ${r.failed.length} file(s) could not be processed.` }),
    table(Object.keys(r.items[0] || {}), r.items.map((i) => Object.values(i))));
  if (!r.valid) return;
  const download = (path, name) => el("button", { type: "button", text: `Download ${name}`, onclick: async () => save(await admin(path, { blob: true }), name) });
  box.append(el("div", { class: "row" }, download("/v1/batch/csv", "predictions.csv"), download("/v1/results/xlsx", "truthlens_results.xlsx")));
}

/* ---------- shell ---------- */

function route() {
  const page = ["check", "accuracy", "admin"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "check";
  for (const name of ["check", "accuracy", "admin"]) $(`page-${name}`).hidden = name !== page;
  for (const a of document.querySelectorAll(".top nav a")) {
    if (a.hash === `#${page}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  if (page === "accuracy") loadAccuracy();
  if (page === "admin") loadAdmin().catch((e) => ($("adminerror").textContent = e.message));
}

async function start() {
  try {
    await call("/v1/me");
  } catch (err) {
    if (err.status === 401) {
      $("keygate").hidden = false;
      document.querySelector("main").hidden = true;
      return;
    }
  }
  $("keygate").hidden = true;
  document.querySelector("main").hidden = false;
  try {
    const me = await call("/v1/me");
    maxUploadMb = me.max_upload_mb || maxUploadMb;
    $("caps").textContent = `Any length, up to ${maxUploadMb} MB each.`;
  } catch { /* the server checks the size again */ }
  try {
    const s = await call("/v1/model-summary");
    if (s.available) {
      if (s.thresholds) thresholds = Array.isArray(s.thresholds) ? { low: s.thresholds[0], high: s.thresholds[1] } : s.thresholds;
      $("model").textContent = `Live model ${s.version}, test AUC ${s.metrics.nested_auc.point.toFixed(2)}.`;
    } else {
      $("model").textContent = "No trained model yet.";
    }
  } catch (err) {
    $("model").textContent = err.message;
  }
  route();
}

function setTheme(value) {
  if (value === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = value;
  localStorage.setItem("theme", value);
  $("theme").value = value;
}

setTheme(localStorage.getItem("theme") || "auto");
$("theme").addEventListener("change", (e) => setTheme(e.target.value));
$("ask").addEventListener("submit", analyse);
$("files").addEventListener("change", showChosen);
$("clear-files").addEventListener("click", () => {
  $("files").value = "";
  showChosen();
  lens("idle", "Ready", "no file yet", 0);
  say("Give me a video or image and I will tell you whether it looks real or AI-generated.");
});
$("link").addEventListener("input", refreshForm);
for (const r of document.querySelectorAll("input[name=source]")) r.addEventListener("change", refreshForm);
for (const type of ["dragenter", "dragover"]) $("drop").addEventListener(type, (e) => { e.preventDefault(); $("drop").classList.add("over"); });
for (const type of ["dragleave", "drop"]) $("drop").addEventListener(type, (e) => { e.preventDefault(); $("drop").classList.remove("over"); });
$("drop").addEventListener("drop", (e) => { $("files").files = e.dataTransfer.files; showChosen(); });
$("keygate").addEventListener("submit", async (e) => {
  e.preventDefault();
  userKey = $("userkey").value;
  $("keyerror").textContent = "";
  try {
    await call("/v1/me");
    await start();
  } catch (err) {
    userKey = "";
    $("keyerror").textContent = err.message;
  }
});
$("adminsign").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("adminerror").textContent = "";
  adminKey = $("adminkey").value;
  $("adminkey").value = "";
  try {
    await admin("/v1/folders");
    await loadAdmin();
  } catch (err) {
    adminKey = "";
    $("adminerror").textContent = err.message;
  }
});
window.addEventListener("hashchange", route);
window.addEventListener("unhandledrejection", () => say("Something went wrong on this page. Reload it and try again."));
$("voice").addEventListener("click", () => {
  speaking = !speaking;
  localStorage.setItem("voice", speaking ? "on" : "off");
  if (!speaking) synth.cancel();
  showVoice();
  if (speaking) say("Voice on. I will read out each result.", true);
});
synth?.addEventListener("voiceschanged", showVoice);
showVoice();
checkServer();
setInterval(checkServer, 20000);
start();
