/* Analysis of a debate video, shared by the Analyze and Demo pages. Needs engine.js and debate.js.
   Analyze page: videos processed beforehand by tools/debate_heat (data/videos/ID.json), played as if live.
   Demo page: the team's scripted debate, scored in the browser with the lexicon (DEBATE.build). */
const $ = id => document.getElementById(id);
const K = 0.3, clamp = (x, a, b) => Math.max(a, Math.min(b, x)), tf = DEBATE.tfmt;
// No words read yet (voice only): the tone is taken as neutral.
const temp = (a, v) => a == null ? null : clamp(a + K * (50 - (v == null ? 50 : v)), 0, 100);
// Fixed default thresholds (the settings panel was removed: a value saved earlier could not be changed back).
let cfg = Object.assign({}, DEBATE.DEFAULTS);
let cues = [], D = null, now = 0, vurl = null, total = 0, SEGS = null, NAMES = [], busy = false, timer = null, label = "", PRE = null;
const video = $("pvideo"), hasVideo = () => !!vurl;
const live = () => $("f-live").checked;
const upTo = () => live() ? now : Infinity;
const tagOf = (T, rel) => T == null ? ["–", "v-no"] : rel < cfg.rel ? ["not enough data", "v-no"] : T >= 90 ? ["very heated", "v-bad"] : T >= cfg.hot ? ["heated", "v-bad"] : T >= 30 ? ["usual", "v-ok"] : ["calm", "v-ok"];
const initials = s => s.split(/\s+/).map(w => w[0]).join("").slice(0, 2).toUpperCase();

// ---------------------------------------------------------------- analysis
// A video processed offline: the same shape as DEBATE.build, read from the file instead of computed.
function fromPre(J) {
  const MODRE = /modérat|moderat|présentat|animat|host|chair|président de séance/i, isMod = s => J.mods.includes(s) || MODRE.test(s);
  const med = J.med;
  const turns = J.turns.map(t => ({spk: t.spk, t0: t.t0, t1: t.t1, text: t.text, words: t.words, comp: t.comp,
    p: t.a == null ? null : {a: t.a, v: t.v == null ? 50 : t.v, med}, r: {events: t.events, words: t.words}, rel: {score: t.rel, weakest: "length"}}));
  const steps = J.steps.map(s => ({t: s.t, a: s.a, v: s.v, rel: s.rel, changes: s.changes, comp: s.comp, x: {pre: s.drv || []},
    spk: Object.fromEntries(Object.entries(s.spk).map(([k, q]) => [k, {active: q.active, a: q.active ? q.a : null, v: q.active ? q.v : null, rel: q.active ? q.rel : 0, comp: q.comp, x: null}]))}));
  // Rapid exchanges: the same turn-taking rule as DEBATE.build.
  const alerts = []; let cur = null;
  for (const s of steps) { if (s.changes >= DEBATE.FIXED.rapidN) { if (!cur) cur = {kind: "rapid", t0: s.t - DEBATE.FIXED.step, ta: s.t, t1: s.t, level: 0}; cur.t1 = s.t; cur.level = Math.max(cur.level, s.changes); } else if (cur) { alerts.push(cur); cur = null; } }
  if (cur) alerts.push(cur);
  return {cues: J.cues, turns, steps, end: J.duration, lang: J.lang, spks: J.spks, isMod, cfg, alerts, pre: true};
}
function analyse() {
  if (PRE) D = fromPre(PRE);
  else if (!cues.length) { D = null; render(); return; }
  else D = DEBATE.build(cues, LANG === "french" ? "fr" : LANG === "english" ? "en" : "auto", Object.assign({}, cfg, {spks: SEGS ? NAMES : undefined}));
  for (const p of D.steps) { p.T = temp(p.a, p.v); for (const s in p.spk) { const q = p.spk[s]; q.T = temp(q.a, q.v); } }
  for (const t of D.turns) t.T = t.p ? temp(t.p.a, t.p.v) : null;
  D.total = Math.max(D.end, total || 0, 1);
  D.moments = moments();
  drawSet(); render();
}
function runs(test) {
  const out = []; let cur = null;
  for (const p of D.steps) { if (test(p)) { if (!cur) cur = {t0: p.t - DEBATE.FIXED.step, t1: p.t, pts: []}; cur.t1 = p.t; cur.pts.push(p); } else if (cur) { out.push(cur); cur = null; } }
  if (cur) out.push(cur);
  return out.filter(e => e.t1 - e.t0 >= cfg.hotFor);
}
function moments() {
  const out = [], peak = (e, f) => e.pts.reduce((m, p) => f(p) > f(m) ? p : m, e.pts[0]);
  for (const e of runs(p => p.T != null && p.T >= cfg.hot && p.rel >= cfg.rel)) { const p = peak(e, p => p.T);
    out.push({kind: "debate", t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.T, rel: p.rel, x: p.x}); }
  for (const s of D.spks.filter(s => !D.isMod(s))) {
    for (const e of runs(p => { const q = p.spk[s]; return q && q.active && q.T != null && q.T >= cfg.hot && q.rel >= cfg.rel; })) { const p = peak(e, p => p.spk[s].T);
      out.push({kind: "speaker", spk: s, t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.spk[s].T, rel: p.spk[s].rel, x: p.spk[s].x}); }
  }
  for (const a of D.alerts.filter(a => a.kind === "rapid")) out.push({kind: "rapid", t0: a.t0, ta: a.ta, t1: a.t1, n: a.level});
  for (const e of runs(p => p.T != null && p.T >= cfg.hot && p.rel < cfg.rel)) { const p = peak(e, p => p.T);
    out.push({kind: "low", t0: e.t0, ta: e.t0 + cfg.hotFor, t1: e.t1, T: p.T, rel: p.rel, x: p.x}); }
  for (const m of out) m.words = m.x ? (m.x.pre || DEBATE.drivers(m.x, "arousal", 1, 5)) : [];
  return out.sort((a, b) => a.ta - b.ta);
}
const MTITLE = {debate: () => "The debate heats up", speaker: m => `Sustained heat: ${m.spk}`, rapid: () => "Rapid exchanges", low: () => "High reading, not reliable enough"};
function mtext(m) {
  if (m.kind === "rapid") return `${m.n} changes of speaker in ${DEBATE.FIXED.rapidWin} s: likely interruptions.`;
  const w = m.words.length ? ` Words: ${m.words.map(esc).join(", ")}.` : "";
  return `Temperature up to ${Math.round(m.T)}, reliability ${m.rel}/100${m.kind === "low" ? " (below the threshold: not flagged)" : ""}, for ${Math.round(m.t1 - m.t0)} s.${w}`;
}

// ---------------------------------------------------------------- rendering
function render() {
  const was = $("an").hidden; $("an").hidden = !D && !vurl;
  if (was && !$("an").hidden) fit();
  if (!D) return;
  chartT(); chartAV(); lists(); tick();
}
let W = 960;
const cw = id => Math.max(320, Math.round($(id).clientWidth || 960));
function axis(H, x) { let g = ""; const step = D.total > 1200 ? 300 : D.total > 400 ? 60 : 30;
  for (let t = 0; t <= D.total; t += step) g += `<text x="${x(t)}" y="${H - 4}" text-anchor="${t === 0 ? "start" : "middle"}">${tf(t)}</text>`; return g; }
function path(pts, x, y) { let d = "", pen = false; for (const [t, v] of pts) { if (v == null) { pen = false; continue; } d += `${pen ? "L" : "M"}${x(t).toFixed(1)},${y(v).toFixed(1)}`; pen = true; } return d; }
function hit(el, x, w) { const svg = el.querySelector("svg"); svg.onclick = e => { const b = svg.getBoundingClientRect(); seek(D.total * ((e.clientX - b.left) / b.width * w - 8) / (w - 16)); }; el._x = x; }
function chartT() {
  const W = cw("chartT"), big = document.fullscreenElement === $("cinema");
  const H = big ? 84 + (studioLayout.extra || 0) : innerHeight < 800 ? 82 : innerHeight < 1000 ? 92 : 108, l = 8, r = 8, lane = 7, top = 16, h = H - 38, x = t => l + (W - l - r) * t / D.total, y = v => top + h * (1 - v / 100), lim = upTo();
  const st = D.steps.filter(p => p.t <= lim + 0.01);
  let g = "";
  for (const c of D.cues.filter(c => c.t0 <= lim)) g += `<rect x="${x(c.t0)}" width="${Math.max(1, x(Math.min(c.t1, lim)) - x(c.t0))}" y="0" height="${lane}" style="fill:${DEBATE.color(D, c.spk)}"><title>${esc(c.spk)} · ${tf(c.t0)}</title></rect>`;
  for (const m of D.moments.filter(m => m.kind !== "rapid" && m.ta <= lim)) g += `<rect x="${x(m.t0)}" width="${Math.max(2, x(Math.min(m.t1, lim)) - x(m.t0))}" y="${top}" height="${h}" class="${m.kind === "low" ? "an-low" : "an-flag"}"><title>${esc(MTITLE[m.kind](m))} · ${tf(m.ta)}</title></rect>`;
  for (const v of [0, 50, 100]) g += `<line x1="${l}" x2="${W - r}" y1="${y(v)}" y2="${y(v)}" class="grid"></line>`;
  g += `<line x1="${l}" x2="${W - r}" y1="${y(cfg.hot)}" y2="${y(cfg.hot)}" class="thr"></line><text x="${W - r}" y="${y(cfg.hot) - 4}" text-anchor="end" class="thrl">threshold ${cfg.hot}</text>`;
  g += `<path d="${path(st.map(p => [p.t, p.rel < cfg.rel ? p.T : null]), x, y)}" class="tline low"></path><path d="${path(st.map(p => [p.t, p.rel >= cfg.rel ? p.T : null]), x, y)}" class="tline"></path>`;
  for (const m of D.moments.filter(m => m.kind === "speaker" && m.ta <= lim)) g += `<path d="M${x(m.ta) - 6},${top - 9} l6,9 l6,-9 z" style="fill:${DEBATE.color(D, m.spk)}"><title>${esc(MTITLE.speaker(m))} · ${tf(m.ta)}</title></path>`;
  // Cursor drawn at the playhead (not at 0: the chart is redrawn every 2 s while live), below the speaker lane.
  const cx = x(Math.min(now, D.total)).toFixed(1);
  g += axis(H, x) + `<line class="cursor" x1="${cx}" x2="${cx}" y1="${lane + 4}" y2="${top + h}"></line>`;
  $("chartT").innerHTML = `<svg class="tl pg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Temperature of the debate over time">${g}</svg>`; hit($("chartT"), x, W);
  $("chartLeg").innerHTML = D.spks.map(s => `<span><i style="background:${DEBATE.color(D, s)}"></i>${esc(s)}</span>`).join("") + '<span><i class="lg-flag"></i>flagged</span><span><i class="lg-dash"></i>not reliable</span>';
}
const hasData = () => D && D.steps.length;
function chartAV() {
  // Legend band on top (0-24 px), the curves and the cursor below it, so they never cross the legend.
  const W = cw("chartAV"), H = 176, l = 8, r = 8, top = 32, h = 118, x = t => l + (W - l - r) * t / D.total, y = v => top + h * (1 - v / 100), lim = upTo();
  const st = D.steps.filter(p => p.t <= lim + 0.01);
  let g = `<line x1="${l}" x2="${W - r}" y1="${y(50)}" y2="${y(50)}" class="grid"></line>`;
  g += `<path d="${path(st.map(p => [p.t, p.a]), x, y)}" class="an-a"></path><path d="${path(st.map(p => [p.t, p.v]), x, y)}" class="an-v"></path>`;
  g += `<text x="${l + 4}" y="16" class="an-a-l">intensity</text><text x="${l + 80}" y="16" class="an-v-l">tone (low = negative)</text>`;
  const cx = x(Math.min(now, D.total)).toFixed(1);
  g += axis(H, x) + `<line class="cursor" x1="${cx}" x2="${cx}" y1="${top - 4}" y2="${top + h}"></line>`;
  $("chartAV").innerHTML = `<svg class="tl pg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Intensity and tone over time">${g}</svg>`; hit($("chartAV"), x, W);
}
const tl = t => `<button type="button" class="tlink" data-t="${t}">${tf(t)}</button>`;
function lists() {
  const lim = upTo();
  const ms = D.moments.filter(m => m.ta <= lim);
  if ($("moments")) $("moments").innerHTML = ms.length ? ms.map(m => `<div class="an-m ${m.kind}"${m.spk ? ` style="--c:${DEBATE.color(D, m.spk)}"` : ""} data-a="${m.ta}" data-b="${m.t1}">${tl(m.ta)} <b>${esc(MTITLE[m.kind](m))}</b><p class="small">${mtext(m)}</p></div>`).join("")
    : `<p class="small an-quiet">${busy ? "Nothing yet." : "Nothing flagged" + (live() && D.total - now > 1 ? " so far." : ".")}</p>`;
  const turns = D.turns.filter(t => t.t0 <= lim && t.T != null);
  // The hottest (up to 4) and coolest (up to 3) passages said so far; early on, the passages are shared out
  // between both lists so that each shows up as soon as there are two passages. Never in both lists.
  const byT = [...turns].sort((a, b) => b.T - a.T), nh = Math.min(4, Math.ceil(byT.length / 2));
  const top = byT.slice(0, nh), cool = byT.slice(nh).reverse().slice(0, 3);
  const rows = ts => ts.map(t => `<tr><td>${tl(t.t0)}</td><td>${esc(t.spk)}</td><td class="num">${Math.round(t.T)}</td><td class="num">${t.rel.score}</td><td>${DEBATE.marked(t)}</td></tr>`).join("");
  const group = (label, cls) => `<tr class="hc-g ${cls}"><td colspan="5">${label}</td></tr>`;
  $("hot").innerHTML = top.length ? `<div class="tbl"><table><thead><tr><th>Time</th><th>Speaker</th><th>Temp.</th><th>Reliability</th><th>Passage</th></tr></thead><tbody>${group("Hottest", "hot")}${rows(top)}${cool.length ? group("Coolest", "cool") + rows(cool) : ""}</tbody></table></div>` : '<p class="small">–</p>';
  // Word effect on the temperature, relative to the parliamentary median: intensity minus 0.3 × tone (tone on 0..1).
  const agg = {};
  for (const t of turns) { if (!t.p) continue; for (const e of t.r.events) { const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2; const g = agg[e.w] = agg[e.w] || {n: 0, d: 0}; g.n++; g.d += d; } }
  const ws = Object.entries(agg).filter(([, g]) => g.d > 0).sort((a, b) => b[1].d - a[1].d).slice(0, 12);
  $("words").innerHTML = ws.length ? `<div class="tbl"><table><thead><tr><th>Word</th><th>Times</th><th>Effect (sum)</th></tr></thead><tbody>${ws.map(([w, g]) => `<tr><td>${esc(w)}</td><td class="num">${g.n}</td><td class="num">+${(100 * g.d).toFixed(0)}</td></tr>`).join("")}</tbody></table></div><p class="small">Effect: how far the word's scores sit above the parliamentary median, in hundredths, summed over its uses.</p>` : '<p class="small">–</p>';
  document.querySelectorAll("#moments .tlink, #hot .tlink").forEach(b => b.onclick = () => seek(+b.dataset.t + 0.01));
}
function wordsHtml(t) {
  if (!t || !t.p) return t ? esc(t.text) : "";
  let html = "", pos = 0; const txt = t.text.replace(/’/g, "'");
  for (const e of t.r.events) {
    const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2, a = Math.min(1, Math.abs(d) / 0.3);
    if (a < 0.5 || e.w.length < 3) continue;
    html += esc(t.text.slice(pos, e.at)) + `<mark class="${d > 0 ? "hot" : "cool"}" style="--a:${Math.round(a * 70)}%" title="${d > 0 ? "+" : "−"}${Math.abs(100 * d).toFixed(0)}">${esc(t.text.slice(e.at, e.at + e.len))}</mark>`;
    pos = e.at + e.len;
  }
  return html + esc(t.text.slice(pos));
}
// Subtitle on the video: the current cue, its words coloured with the scores of the passage it belongs to.
function capHtml(c, t) {
  if (!t || !t.p || t.spk !== c.spk) return esc(c.text);
  const eff = {};
  for (const e of t.r.events) { const d = (e.a - t.p.med.arousal) - K * (e.v - t.p.med.valence) / 2; if (Math.abs(d) >= 0.2 && e.w.length >= 3) eff[t.text.slice(e.at, e.at + e.len).toLowerCase()] = d; }
  return esc(c.text).replace(/[\p{L}'’-]+/gu, w => { const d = eff[w.toLowerCase()]; return d == null ? w : `<mark class="${d > 0 ? "hot" : "cool"}" style="--a:${Math.round(Math.min(1, Math.abs(d) / 0.3) * 80)}%">${w}</mark>`; });
}
let lastLines = -1;
function tick() {
  if (!D) return;
  $("pclock").textContent = `${tf(now)} / ${tf(D.total)}`;
  for (const id of ["chartT", "chartAV"]) { const el = $(id), c = el.querySelector(".cursor"); if (c && el._x) { const X = el._x(Math.min(now, D.total)); c.setAttribute("x1", X); c.setAttribute("x2", X); } }
  const p = D.steps.filter(x => x.t <= now + 0.01).pop();
  const [lab, cl] = tagOf(p && p.T, p ? p.rel : 0);
  const hotNow = !!(p && p.T >= cfg.hot && p.rel >= cfg.rel), Tn = p && p.T != null ? Math.round(p.T) : "–";
  // Before the first reading (the first seconds of a video): an animated "Analyzing…" instead of a dash.
  const warming = !p && D.steps.length > 0 && now < D.steps[0].t;
  if (warming !== tick.warm) {
    tick.warm = warming;
    const dots = '<span class="anz">Analyzing<i>.</i><i>.</i><i>.</i></span>';
    if (warming) { $("sT").innerHTML = dots; $("hT").innerHTML = dots; }
  }
  if (!warming) { $("sT").textContent = Tn; $("hT").textContent = Tn; }
  $("sT").className = "sd-v num" + (warming ? " warming" : hotNow ? " hot" : p && p.rel < cfg.rel ? " low" : "");
  $("hT").className = "hud-v num" + (warming ? " warming" : "");
  $("hud").className = "hud" + (hotNow ? " hot" : ""); $("hTag").textContent = warming ? "" : lab;
  $("sG").style.width = (p && p.T != null ? p.T : 0) + "%"; $("sG").className = hotNow ? "hot" : ""; $("sGt").style.left = cfg.hot + "%";
  $("sTag").textContent = lab; $("sTag").className = "chip " + cl; $("sTag").hidden = warming;
  $("sA").textContent = p && p.a != null ? Math.round(p.a) : "–"; $("sV").textContent = p && p.v != null ? Math.round(p.v) : "–";
  $("sR").textContent = p ? `${p.rel}` : "–"; $("sR").className = "v num" + (p && p.rel < cfg.rel ? " low" : "");
  if (D.pre) { const c = p && p.comp || {}, f = x => x == null ? "–" : Math.round(x);
    $("sCt").textContent = f(c.text); $("sCv").textContent = f(c.voice); $("sCo").textContent = f(c.overlap);
    $("hCt").textContent = f(c.text); $("hCv").textContent = f(c.voice); $("hCo").textContent = f(c.overlap); }
  // Studio side panel: the same readings as the side box.
  $("hA").textContent = $("sA").textContent; $("hV").textContent = $("sV").textContent; $("hR").textContent = $("sR").textContent;
  $("hG").style.width = $("sG").style.width; $("hGt").style.left = cfg.hot + "%";
  const t = D.turns.filter(x => x.t0 <= now + 0.01).pop(), cur = D.cues.filter(c => c.t0 <= now && c.t1 > now).pop();
  const key = t ? D.turns.indexOf(t) : -1;
  if (key !== lastLines) { lastLines = key;
    $("nowMeta").textContent = t && t.T != null ? `· this passage: temperature ${Math.round(t.T)}, reliability ${t.rel.score}/100` : ""; }
  const sp = D.spks.filter(s => !D.isMod(s));
  $("spkNow").innerHTML = p && sp.length > 1 ? sp.map(s => { const q = p.spk[s]; const [l2, c2] = !q || !q.active ? ["not speaking", "v-no"] : tagOf(q.T, q.rel);
    return `<span class="an-sp" style="--c:${DEBATE.color(D, s)}"><i></i>${esc(s)} <b class="num">${q && q.active && q.T != null ? Math.round(q.T) : "–"}</b> <span class="chip ${c2}">${l2}</span></span>`; }).join("") : "";
  // On the drawn set (no video): who speaks, lower third and subtitle.
  $("cap").hidden = !cur || !cur.text;
  if (cur && cur !== tick.cue) { tick.cue = cur; $("capN").textContent = cur.spk; $("capN").style.background = DEBATE.color(D, cur.spk); $("capT").innerHTML = capHtml(cur, t); }
  $("hSp").innerHTML = $("spkNow").innerHTML ? sp.map(s => { const q = p.spk[s]; return `<span style="--c:${DEBATE.color(D, s)}">${esc(s)} <b class="num">${q && q.active && q.T != null ? Math.round(q.T) : "–"}</b></span>`; }).join("") : "";
  document.querySelectorAll(".pl-tile").forEach(el => el.classList.toggle("on", !!cur && el.dataset.s === cur.spk));
  document.querySelectorAll("#moments .an-m").forEach(el => el.classList.toggle("now", +el.dataset.a <= now && now < Math.max(+el.dataset.b, +el.dataset.a + 12)));
  if (SEGS) document.querySelectorAll(".edrow").forEach(el => { const g = SEGS[+el.dataset.i]; el.classList.toggle("now", g.t0 <= now && g.t1 > now); });
  if (live() && Math.floor(now / 2) !== tick.k) { tick.k = Math.floor(now / 2); chartT(); chartAV(); lists(); }
  vcSync();
}
function drawSet() {
  $("pset").hidden = hasVideo();
  $("pset").innerHTML = D.spks.map(s => `<div class="pl-tile${D.isMod(s) ? " mod" : ""}" data-s="${esc(s)}" style="--c:${DEBATE.color(D, s)}"><div class="pl-av">${esc(initials(s))}<i></i><i></i><i></i></div><div class="pl-tn">${esc(s)}</div></div>`).join("");
}

// ---------------------------------------------------------------- playback
function stop() { if (timer) clearInterval(timer); timer = null; $("pplay").textContent = "Play"; if (typeof vcSync === "function" && D) { vcSync(); wake(); } }
function play() {
  if (!D) return;
  if (hasVideo()) { video.paused ? video.play().catch(() => {}) : video.pause(); return; }
  if (timer) { stop(); return; }
  if (now >= D.total - 0.1) now = 0;
  $("pplay").textContent = "Pause"; let last = performance.now();
  timer = setInterval(() => { const t = performance.now(); now = Math.min(D.total, now + (t - last) / 1000 * +$("pspeed").value); last = t; tick(); if (now >= D.total) stop(); }, 200);
}
function seek(t) { now = clamp(t, 0, D ? D.total : 0); if (hasVideo()) video.currentTime = now; tick.k = null; tick(); }
video.addEventListener("timeupdate", () => { now = video.currentTime; tick(); });
video.addEventListener("seeked", () => { now = video.currentTime; tick.k = null; tick(); });
video.addEventListener("loadedmetadata", () => { if (isFinite(video.duration)) { total = video.duration; if (D) { D.total = Math.max(D.end, total); render(); } } });
function setMedia(url) {
  stop(); vurl = url; now = 0; total = 0; tick.k = null; tick.cue = null; lastLines = -1;
  video.hidden = !url; $("psim").hidden = true;   // the control bar on the video drives both cases
  // Leaving a video: pause it and unload it, or its sound would go on playing after "Back".
  video.pause();
  if (url) video.src = url; else { video.removeAttribute("src"); video.load(); }
}
// Studio mode: the analysis full screen (the video, its subtitle, a temperature badge and the curve below).
// It is opened by the player's own full-screen icon, a double click on the video, or the F key; Escape,
// the same icon or F close it.
let studio = false;
async function exitAll() { while (document.fullscreenElement) { try { await document.exitFullscreen(); } catch (e) { break; } } }
function fullscreen() {
  const el = $("cinema");
  try { const p = document.fullscreenElement ? exitAll() : (el.requestFullscreen || el.webkitRequestFullscreen).call(el); if (p && p.catch) p.catch(() => { /* refused */ }); }
  catch (e) { /* refused */ }
}
video.addEventListener("dblclick", e => { e.preventDefault(); fullscreen(); });
// Our own control bar (#vc). Chrome's player does not pass clicks on its buttons to the page, so its full-screen
// icon could not open studio mode; this bar's icon does. It hides while the video plays and the mouse rests.
// The same bar drives the drawn set of the Demo page (no video file): there it plays the timed transcript.
const vc = $("vc"), seekBar = $("vcSeek");
let seeking = false, idleT = null;
const isPlaying = () => hasVideo() ? !video.paused : !!timer;
const vcLength = () => hasVideo() ? (isFinite(video.duration) ? video.duration : 0) : (D ? D.total : 0);
function vcSync() {
  const media = hasVideo(), d = vcLength(), cur = media ? (video.currentTime || 0) : now;
  vc.classList.toggle("playing", isPlaying()); vc.classList.toggle("novideo", !media);
  vc.classList.toggle("muted", media && (video.muted || video.volume === 0));
  $("vcPlay").setAttribute("aria-label", isPlaying() ? "Pause" : "Play");
  $("vcTime").textContent = `${tf(cur)} / ${tf(d)}`;
  if (!seeking && d) seekBar.value = Math.round(1000 * cur / d);
  seekBar.style.setProperty("--p", (seekBar.value / 10) + "%");
}
function wake() {
  $("frame").classList.remove("idle"); clearTimeout(idleT);
  if (isPlaying()) idleT = setTimeout(() => { if (isPlaying()) $("frame").classList.add("idle"); }, 2500);
}
["play", "pause", "timeupdate", "volumechange", "loadedmetadata", "seeked"].forEach(t => video.addEventListener(t, vcSync));
video.addEventListener("play", wake); video.addEventListener("pause", wake);
$("frame").addEventListener("mousemove", wake); $("frame").addEventListener("mouseleave", () => { if (isPlaying()) $("frame").classList.add("idle"); });
video.addEventListener("click", () => { play(); wake(); });
$("pset").addEventListener("click", () => { play(); wake(); });
$("vcPlay").onclick = e => { play(); wake(); e.currentTarget.blur(); };
$("vcMute").onclick = e => { video.muted = !video.muted; e.currentTarget.blur(); };
$("vcFs").onclick = e => { fullscreen(); e.currentTarget.blur(); };
seekBar.addEventListener("input", () => { seeking = true; seekBar.style.setProperty("--p", (seekBar.value / 10) + "%"); const d = vcLength(); if (d) $("vcTime").textContent = `${tf(d * seekBar.value / 1000)} / ${tf(d)}`; });
seekBar.addEventListener("change", () => { const d = vcLength(); seeking = false; if (d) seek(d * seekBar.value / 1000); seekBar.blur(); });
document.addEventListener("fullscreenchange", () => {
  if (document.fullscreenElement === video) {
    // The player's icon puts the bare video full screen: switch to studio mode instead, asked directly so that a
    // refusal leaves the plain video full screen rather than nothing. Already in studio mode: the icon closes it.
    if (studio) exitAll(); else $("cinema").requestFullscreen().catch(() => { /* refused: plain video full screen */ });
    return;
  }
  studio = document.fullscreenElement === $("cinema"); fit();
});
// The stage fills the window below the toolbar, so the video takes the space it can.
function fit() {
  const st = $("an");
  if (!st.hidden) st.style.setProperty("--top", Math.round(st.getBoundingClientRect().top + window.scrollY) + "px");
  if (D) { chartT(); chartAV(); tick(); }
  studioLayout();
}
// Studio mode: the video as tall as the screen allows above the curve, the side panel taking exactly the width
// left (220 px at least) and the video's height, so that only the thin gaps between blocks stay black.
function studioLayout() {
  const c = $("cinema");
  if (document.fullscreenElement !== c) { c.style.gridTemplateColumns = c.style.gridTemplateRows = c.style.alignContent = ""; studioLayout.extra = 0; return; }
  const cs = getComputedStyle(c), gx = parseFloat(cs.columnGap) || 14, gy = parseFloat(cs.rowGap) || 8;
  const W = c.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  // Timeline at its base height (without the extra height it may already have been given).
  const tlBase = c.querySelector(".st-tl").offsetHeight - (studioLayout.extra || 0);
  const H = c.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom) - tlBase - gy;
  let vw = H * 16 / 9, side = W - vw - gx;
  if (side < 220) { side = 220; vw = W - side - gx; }
  const vh = Math.floor(vw * 9 / 16);
  c.style.gridTemplateColumns = `${Math.floor(vw)}px ${Math.floor(side)}px`;
  c.style.gridTemplateRows = `${vh}px auto`; c.style.alignContent = "center";
  // A screen taller than 16:9 (16:10 laptops): the video cannot grow, so the curve takes the height left
  // instead of black bands above and below.
  const extra = Math.max(0, Math.floor(H - vh));
  if (extra !== (studioLayout.extra || 0)) { studioLayout.extra = extra; if (D) chartT(); }
}
let fitT = null; window.addEventListener("resize", () => { clearTimeout(fitT); fitT = setTimeout(fit, 120); });
// The bar above the stage changes height once a debate's title and source are shown: size the stage again.
if (window.ResizeObserver) { const bar = document.querySelector(".tb"); if (bar) new ResizeObserver(() => { cancelAnimationFrame(fit.raf); fit.raf = requestAnimationFrame(fit); }).observe(bar); }
$("f-live").onchange = () => { tick.k = null; if (D) render(); };
$("pplay").onclick = e => { play(); e.currentTarget.blur(); };
document.addEventListener("keydown", e => {
  if (!D || e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable) return;
  if (SEGS && /^[1-9]$/.test(e.key)) { assign(+e.key - 1); return; }
  if (e.key === "f" || e.key === "F") { fullscreen(); return; }
  if (e.key === " " && e.target === document.body) { play(); e.preventDefault(); }
  else if (e.key === "ArrowRight" && !hasVideo()) seek(now + 5); else if (e.key === "ArrowLeft" && !hasVideo()) seek(now - 5);
});

// ---------------------------------------------------------------- sources
// Language of a video brought by the user (Analyze page); the demo detects it.
let LANG = "english", FROMAN = false;
const MODEL = "onnx-community/whisper-base";
const say = t => $("pprogt").textContent = t;
const signal = {cancelled: false};
const segCues = () => SEGS.map(g => ({t0: g.t0, t1: g.t1, spk: g.spk, text: g.text}));
let reT = null;
const reanalyse = () => { clearTimeout(reT); reT = setTimeout(() => { cues = segCues(); analyse(); }, 300); };
function names() { NAMES = $("f-names").value.split(",").map(x => x.trim()).filter(Boolean); if (!NAMES.length) NAMES = ["Speaker 1"]; return NAMES; }
// Entry screen and analysis view (Analyze page only).
function view(stage) { const e = $("entry"); if (!e) return; e.hidden = stage; $("tb").hidden = !stage; if (stage) { scrollTo(0, 0); fit(); } }
$("f-names").onchange = () => { if (!SEGS) return; const old = NAMES; names(); SEGS.forEach(g => { const i = old.indexOf(g.spk); g.spk = NAMES[Math.min(Math.max(i, 0), NAMES.length - 1)]; }); editor(); reanalyse(); };
// The side panel describes either a pre-processed video (three signals) or a video read in the browser (words only).
function panelMode(pre) {
  $("sComp").hidden = !pre; $("hComp").hidden = !pre;
  $("sNote").textContent = pre ? "Words of the last 30 seconds, voices of the last 10. Words are ranked against parliamentary speeches; voices against each speaker's usual level."
    : "Last 30 seconds, all speakers. Rank from 0 to 100 against parliamentary speeches of the same length.";
}

// A video brought by the user: transcribed in the browser, read from its words only.
async function transcribe(f, name) {
  if (busy || !f) return;
  busy = true; signal.cancelled = false; names(); view(true); PRE = null; panelMode(false);
  history.pushState({own: true}, "", location.pathname);   // Back returns to the list (the file cannot be reopened)
  SEGS = []; cues = []; label = name || f.name || "video"; setMedia(URL.createObjectURL(f)); analyse();
  $("tbname").textContent = label;
  $("psrc").textContent = "Transcribing in your browser. You can start the video: the analysis follows as passages arrive.";
  $("pprog").hidden = false; $("f-cancel").hidden = false; $("pbar").removeAttribute("value");
  const mmss = x => x < 90 ? `${Math.max(1, Math.round(x))} s` : `${Math.round(x / 60)} min`;
  const dflt = NAMES[Math.min(1, NAMES.length - 1)];
  try {
    await ASR.transcribeFile(f, {model: MODEL, lang: LANG || null, signal, onStatus: say,
      onSegment: g => { SEGS.push(Object.assign(g, {spk: dflt, manual: false})); reanalyse(); editor(); },
      onProgress: p => { $("pbar").value = p.done / p.total; say(`Transcribed up to ${tf(p.upTo)} · ${p.done} of ${p.total} passages · about ${mmss(p.eta)} left`); }});
    if (!SEGS.length) throw new Error("No speech recognised in this file.");
    say(`Done: ${SEGS.length} passages.`); $("psrc").textContent = "Assign the speakers below the analysis (keys 1 to 9 while the video plays).";
  } catch (e) { say(/no speech/i.test(e.message) && FROMAN ? "No speech in this excerpt. Assemblée nationale videos often open with 15 to 20 minutes of silent test card: go back and start later (for example at 25:00)." : e.message); $("pbar").value = 0; }
  busy = false; $("f-cancel").hidden = true; reanalyse();
}

// Video by link. A direct link to a video file is read by the browser when the other site allows it.
// A page of the Assemblée nationale video site needs the local helper (tools/serve_local.py), which
// downloads one excerpt on request: organisers allowed it for the innovation task only.
const secs = t => { const p = String(t).trim().split(":").map(Number); return p.some(x => !isFinite(x)) ? NaN : p.reduce((a, x) => a * 60 + x, 0); };
const anLink = u => { try { const h = new URL(u); return h.protocol === "https:" && /(^|\.)assemblee-nationale\.fr$/.test(h.hostname); } catch (e) { return false; } };
async function fromLink(url, start, dur) {
  const msg = t => $("l-msg").textContent = t;
  try { new URL(url); } catch (e) { return msg("Paste a full link, starting with https://"); }
  msg("Retrieving the video… This can take a minute or more.");
  try {
    let blob;
    if (anLink(url)) {
      let ping = null; try { const r = await fetch("api/ping", {cache: "no-store"}); if (r.ok) ping = await r.json(); } catch (e) { /* no helper */ }
      if (!ping || !ping.ok) return msg("Videos from the Assemblée nationale site can only be retrieved when the platform runs on your computer (python tools/serve_local.py). Otherwise, download the video and choose the file.");
      if (!ping.ytdlp || !ping.ffmpeg) return msg("The local helper is running, but yt-dlp or ffmpeg is missing on this computer.");
      const r = await fetch(`api/fetch?url=${encodeURIComponent(url)}&start=${start}&dur=${dur}`, {cache: "no-store"});
      if (!r.ok) { let m = "the local helper failed."; try { m = (await r.json()).error || m; } catch (e) { /* not json */ } throw new Error(m); }
      blob = await r.blob();
    } else {
      const r = await fetch(url); if (!r.ok) throw new Error(`the site answered ${r.status}.`);
      blob = await r.blob();
      if (!/^(video|audio)\//.test(blob.type) && blob.type) throw new Error("this link is a web page, not a video file. Use a direct link to an .mp4 or .webm file, or download the video and choose the file.");
    }
    if (!blob.size) throw new Error("empty file.");
    msg(""); FROMAN = anLink(url); await transcribe(blob, url.replace(/^https?:\/\//, "").slice(0, 70)); FROMAN = false;
  } catch (e) { msg("The video could not be read: " + (e.message === "Failed to fetch" ? "the other site does not let a browser read its videos. Download the video and choose the file instead." : e.message)); }
}

// Browser history: an opened debate gets its own entry (index.html#<id>), so the browser's Back button
// returns to the list of debates instead of leaving the page, and Forward or a shared link reopens it.
let CAT = [];
function closeView() {
  signal.cancelled = true; stop(); setMedia(null); cues = []; SEGS = null; PRE = null; D = null;
  $("ped").hidden = true; render(); $("f-media").value = ""; $("pprog").hidden = true; view(false);
}
window.addEventListener("popstate", () => {
  if (!$("entry")) return;
  const s = history.state, item = s && s.debate && CAT.find(v => v.id === s.debate);
  if (item) openVideo(item, true); else closeView();
});

// A debate processed beforehand (tools/debate_heat/process_video.py): its analysis and its video.
async function openVideo(item, fromHistory = false) {
  if (!fromHistory) history.pushState({debate: item.id}, "", "#" + item.id);
  view(true); $("tbname").textContent = item.title; $("psrc").textContent = "Loading…";
  try {
    const J = await fetch(`data/videos/${item.id}.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
    PRE = J; cues = J.cues; SEGS = null; label = J.title;
    let ok = false; try { ok = (await fetch(J.video, {method: "HEAD", cache: "no-store"})).ok; } catch (e) { /* none */ }
    setMedia(ok ? J.video : null); total = J.duration; $("ped").hidden = true;
    panelMode(true);
    $("psrc").textContent = (J.source ? `Source: ${J.source}. ` : "") + (ok ? "Press play: the analysis follows the video as if it were live." : "Video file missing on this site: the transcript plays on a drawn set.");
    analyse();
  } catch (e) { $("psrc").textContent = "This analysis could not be loaded."; }
}

// Speaker attribution of transcribed passages.
function editor() {
  $("ped").hidden = false;
  $("pedkeys").innerHTML = NAMES.map((n, i) => `<span class="small"><kbd>${i + 1}</kbd> ${esc(n)}</span>`).join("");
  $("pedrows").innerHTML = SEGS.map((g, i) => `<p class="passage edrow" data-i="${i}"><button type="button" class="tlink" data-t="${g.t0}">${tf(g.t0)}</button>
    <select data-i="${i}" aria-label="Speaker">${NAMES.map(n => `<option${n === g.spk ? " selected" : ""}>${esc(n)}</option>`).join("")}</select>
    <span class="edtxt" contenteditable="true" data-i="${i}">${esc(g.text)}</span></p>`).join("");
  $("pedrows").querySelectorAll(".tlink").forEach(b => b.onclick = () => seek(+b.dataset.t + 0.01));
  $("pedrows").querySelectorAll("select").forEach(el => el.onchange = () => { const g = SEGS[+el.dataset.i]; g.spk = el.value; g.manual = true; reanalyse(); });
  $("pedrows").querySelectorAll(".edtxt").forEach(el => el.onblur = () => { const g = SEGS[+el.dataset.i], v = el.textContent.trim(); if (v && v !== g.text) { g.text = v; reanalyse(); } });
}
function assign(k) {
  const n = NAMES[k]; if (!n || !SEGS || !SEGS.length) return;
  const i = SEGS.findIndex(g => g.t1 > now); if (i < 0) return;
  SEGS[i].spk = n; SEGS[i].manual = true;
  for (let j = i + 1; j < SEGS.length && !SEGS[j].manual; j++) SEGS[j].spk = n;
  SEGS.forEach((g, j) => { const el = $("pedrows").querySelector(`select[data-i="${j}"]`); if (el) el.value = g.spk; });
  reanalyse();
}
const vtt = () => DEBATE.toVtt(SEGS ? segCues() : cues, 0, "Automatic transcript (Whisper), speakers assigned by hand");
$("ped-vtt").onclick = () => { try { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([vtt()], {type: "text/vtt;charset=utf-8"})); a.download = (label || "debate").replace(/\.[^.]+$/, "") + ".vtt"; document.body.appendChild(a); a.click(); a.remove(); } catch (e) { /* blocked */ } };
$("ped-copy").onclick = async () => { try { await navigator.clipboard.writeText(vtt()); $("ped-copy").textContent = "Copied ✓"; } catch (e) { /* refused */ } };


// Pre-analysed demo: the team's recorded debate at demo/debat.mp4 with its subtitles at demo/debat.vtt.
// Without them, the sample script is played on a drawn set, at speaking pace.
async function demo() {
  SEGS = null; $("ped").hidden = true; LANG = "";
  // The team's filmed debate, processed like the test debates (tools/debate_heat, id team-debate).
  try {
    const r = await fetch("data/videos/team-debate.json", {cache: "no-store"});
    if (r.ok) {
      const J = await r.json(); PRE = J; cues = J.cues; label = J.title;
      let ok = false; try { ok = (await fetch(J.video, {method: "HEAD", cache: "no-store"})).ok; } catch (e) { /* none */ }
      setMedia(ok ? J.video : null); total = J.duration; panelMode(true); analyse(); return;
    }
  } catch (e) { /* fall back to the subtitles or the script below */ }
  try {
    const r = await fetch("demo/debat.vtt", {cache: "no-store"});
    if (r.ok) { const c = DEBATE.parseCues(await r.text());
      if (c.length) { let v = false; try { v = (await fetch("demo/debat.mp4", {method: "HEAD", cache: "no-store"})).ok; } catch (e) { /* none */ }
        cues = c; setMedia(v ? "demo/debat.mp4" : null);
        $("psrc").textContent = v ? "A debate recorded by the team, already transcribed. Press play." : "The transcript of the team's debate (video not yet added).";
        analyse(); return; } }
  } catch (e) { /* fall back */ }
  const sc = DEBATE.parseScript(await fetch("demo/debate_script.txt").then(r => r.text())).filter(l => !l.dir);
  let t = 1; const lines = [];
  for (const l of sc) { if (lines.length) lines[lines.length - 1].t1 = t; lines.push({spk: l.spk, text: l.text, t0: t, t1: null}); t += DEBATE.nWords(l.text) / 2.5 + 0.8; }
  lines[lines.length - 1].t1 = t;
  cues = DEBATE.liveCues(lines, t); setMedia(null);
  $("psrc").textContent = "The scripted debate, played on a drawn set until the team's video is added (about 4 minutes). Press play.";
  analyse();
}

// Page start.
async function startAnalyze() {
  const pick = f => { if (f) transcribe(f); };
  $("f-media").onchange = e => pick(e.target.files[0]);
  const dz = $("drop");
  dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("over"); pick(e.dataTransfer.files[0]); });
  document.querySelectorAll('[name="lang"]').forEach(el => el.onchange = () => { LANG = el.value; if (D && !PRE) analyse(); });
  const range = () => { const on = anLink($("l-url").value.trim()); $("l-range").hidden = !on; };
  $("l-url").oninput = range;
  $("l-form").onsubmit = e => { e.preventDefault();
    const start = secs($("l-start").value), dur = Math.round(+$("l-dur").value * 60);
    if (anLink($("l-url").value.trim()) && (!isFinite(start) || start < 0 || !(dur >= 60 && dur <= 900))) { $("l-msg").textContent = "Start as 1:02:30, duration between 1 and 15 minutes."; return; }
    fromLink($("l-url").value.trim(), start || 0, dur || 300); };
  $("f-cancel").onclick = () => { signal.cancelled = true; };
  // "← Back" behaves like the browser's Back button when the view came with a history entry.
  $("tb-new").onclick = () => { const s = history.state; if (s && (s.debate || s.own)) history.back(); else closeView(); };
  view(false);
  let cat = [];
  try { cat = await fetch("data/videos/index.json", {cache: "no-store"}).then(r => r.ok ? r.json() : []); } catch (e) { /* none yet */ }
  CAT = cat;
  const mins = s => `${Math.round(s / 60)} min`;
  $("vcards").innerHTML = cat.length ? cat.map((v, i) => `<button type="button" class="en-card" data-i="${i}">
      <span class="en-thumb">${v.thumb ? `<img src="${esc(v.thumb)}" alt="" loading="lazy">` : ""}<i class="en-play" aria-hidden="true"></i><span class="en-dur">${tf(v.duration)}</span></span><b>${esc(v.title)}</b>
      <span>${v.lang === "fr" ? "French" : "English"} · ${mins(v.duration)} · ${v.speakers} speakers${v.source ? ` · ${esc(v.source)}` : ""}</span><em>Analyze this debate →</em></button>`).join("")
    : '<p class="small">No debate has been processed yet (tools/debate_heat/process_video.py).</p>';
  $("vcards").querySelectorAll("[data-i]").forEach(b => b.onclick = () => openVideo(cat[+b.dataset.i]));
  // Opened from a link with #<id>, or by Forward after a reload: open that debate directly.
  const start = cat.find(v => "#" + v.id === location.hash);
  if (start) { history.replaceState({debate: start.id}, "", "#" + start.id); openVideo(start, true); }
}
loadPlatform().then(() => { const analyze = !!$("entry"); chrome(analyze ? "index.html" : "demo.html"); if (analyze) startAnalyze(); else demo(); });
