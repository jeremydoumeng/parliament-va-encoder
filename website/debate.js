// Debate analysis shared by the moderator and citizen views. Everything runs in the browser with ENGINE
// (engine.js): subtitles are parsed, every speaking turn and every rolling window is scored with the
// team's lexicon, placed among parliamentary speeches of the same length, and given a reliability
// score. Moderator alerts are raised only on reliable readings.
"use strict";
const DEBATE = (() => {
  // Thresholds the moderator can tune in the interface (defaults are justified on the method page).
  const DEFAULTS = {hot: 80, hotFor: 20, rel: 60, cold: 10, window: 30};
  // Fixed rules: time step, "still speaking" horizon, rapid exchange rule, hysteresis, noise draws.
  const FIXED = {step: 2, active: 20, spkWords: 40, rapidN: 4, rapidWin: 30, hyst: 5, noiseK: 20, noiseP: 0.2};
  const MOD = /modérat|moderat|présentat|animat|journalist|host|chair|speaker of/i;
  const nWords = s => (String(s).match(/\S+/g) || []).length;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const tfmt = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

  // ---------------------------------------------------------------- parsing
  function parseCues(raw) {
    const out = [];
    for (const b of String(raw).replace(/\r/g, "").split(/\n\s*\n/)) {
      const m = b.match(/((?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3})\s*-->\s*((?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3})/); if (!m) continue;
      const sec = s => s.replace(",", ".").split(":").reduce((a, x) => a * 60 + parseFloat(x), 0);
      const lines = b.split("\n").filter(l => !/-->/.test(l) && !/^\d+$/.test(l.trim()) && !/^(WEBVTT|NOTE)/.test(l));
      let txt = lines.join(" ").trim(), spk = null;
      const v = txt.match(/^<v(?:\.[^ >]*)?\s+([^>]+)>/); if (v) spk = v[1].trim();
      txt = txt.replace(/<[^>]+>/g, "").trim();
      const n = !spk && txt.match(/^-?\s*([A-ZÀ-Ý][\p{L}'’.\- ]{1,40}?)\s?:\s+(.*)$/u);
      if (n && n[1].split(/\s+/).length <= 4) { spk = n[1].trim(); txt = n[2]; }
      else if (!spk && /^-\s/.test(txt)) { spk = "-"; txt = txt.replace(/^-\s*/, ""); }
      const bracket = /\[[^\]]*\]/.test(txt); txt = txt.replace(/\[[^\]]*\]/g, "").trim();   // [applaudissements], [non transcrit]
      if (txt || (bracket && spk)) out.push({t0: sec(m[1]), t1: sec(m[2]), spk, text: txt});
    }
    let cur = "Intervenant 1";
    for (const c of out) { if (c.spk === "-") c.spk = cur === "Intervenant 1" ? "Intervenant 2" : "Intervenant 1"; if (c.spk) cur = c.spk; else c.spk = cur; }
    return out;
  }
  // ---------------------------------------------------------------- live control room ("régie")
  // A debate script: one line per speaking turn, "NAME : text". Lines starting with # are comments;
  // lines in [brackets] are stage directions, shown to the operator and never scored.
  function parseScript(raw) {
    const out = []; let cur = "Intervenant";
    for (const line of String(raw).replace(/\r/g, "").split(/\n+/).map(l => l.trim()).filter(Boolean)) {
      if (line.startsWith("#")) continue;
      if (/^\[.*\]$/.test(line)) { out.push({dir: line.slice(1, -1)}); continue; }
      const n = line.match(/^([A-ZÀ-Ý][\p{L}'’.\- ]{1,40}?)\s?:\s+(.*)$/u);
      let txt = line; if (n && n[1].split(/\s+/).length <= 4) { cur = n[1].trim(); txt = n[2]; }
      out.push({spk: cur, text: txt});
    }
    return out;
  }
  // Subtitle-sized pieces of a line: sentences, then at most ~14 words each.
  function chunks(text) {
    const out = [];
    for (const s of String(text).split(/(?<=[.!?…;:])\s+/).filter(Boolean)) {
      const w = s.split(/\s+/), n = Math.ceil(w.length / 14), k = Math.ceil(w.length / n);   // balanced pieces, no stray last word
      for (let i = 0; i < w.length; i += k) out.push(w.slice(i, i + k).join(" "));
    }
    const merged = [];   // very short pieces ("Non !") join the previous one
    for (const c of out) { if (merged.length && nWords(c) < 4 && nWords(merged[merged.length - 1]) < 12) merged[merged.length - 1] += " " + c; else merged.push(c); }
    return merged.length ? merged : [""];
  }
  // Cues of a live debate. Each line was started by the operator at t0 (and ended at t1, the next press, or
  // is still running). Its words are released at a speaking rate of 2.5 words a second (150 a minute), never
  // after t1: what is said is analysed while it is said, and earlier readings never change afterwards.
  function liveCues(lines, now, rate = 2.5, final = false) {
    const out = [];
    for (const L of lines) {
      const end = L.t1 == null ? now : L.t1;
      // An improvised line is typed by the operator after it started: its words count from the moment
      // they are entered (tx), so that a reading already shown never changes afterwards.
      const t0 = L.tx != null ? L.tx : L.t0;
      if (!L.text || L.tx != null) out.push({t0: L.t0, t1: Math.max(L.t0 + 0.5, !L.text ? end : Math.min(L.tx, end)), spk: L.spk, text: ""});
      if (!L.text) continue;
      const cs = chunks(L.text); let w = 0;
      const starts = cs.map(c => { const s = Math.min(t0 + w / rate, L.t1 == null ? Infinity : L.t1); w += nWords(c); return s; });
      cs.forEach((c, i) => { const s = starts[i]; if (s > now) return;
        const e = Math.min(i + 1 < cs.length ? starts[i + 1] : t0 + w / rate, end, now);
        out.push({t0: s, t1: Math.max(e, s + 0.5), spk: L.spk, text: c}); });
    }
    return out;
  }
  const stamp = (t, sep) => { const ms = Math.max(0, Math.round(t * 1000)), h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60, s = Math.floor(ms / 1000) % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}${sep}${String(ms % 1000).padStart(3, "0")}`; };
  // Timed subtitles of a live session, to replay it in sync with the filmed video. offset shifts every cue
  // (seconds between the start of the recording and the start of the session).
  function toVtt(cues, offset = 0, note = "") {
    return "WEBVTT\n" + (note ? `NOTE ${note}\n` : "") + "\n" + cues.map(c => `${stamp(c.t0 + offset, ".")} --> ${stamp(c.t1 + offset, ".")}\n<v ${c.spk}>${c.text || "[non transcrit]"}\n`).join("\n");
  }
  function toSrt(cues, offset = 0) {
    return cues.map((c, i) => `${i + 1}\n${stamp(c.t0 + offset, ",")} --> ${stamp(c.t1 + offset, ",")}\n${c.spk} : ${c.text || "[non transcrit]"}\n`).join("\n");
  }

  function parsePaste(raw) {
    const out = []; let t = 0, cur = "Intervenant";
    for (const line of String(raw).split(/\n+/).map(l => l.trim()).filter(Boolean)) {
      const n = line.match(/^([A-ZÀ-Ý][\p{L}'’.\- ]{1,40}?)\s?:\s+(.*)$/u);
      let txt = line; if (n && n[1].split(/\s+/).length <= 4) { cur = n[1].trim(); txt = n[2]; }
      const d = Math.max(2, nWords(txt) / 2.5); out.push({t0: t, t1: t + d, spk: cur, text: txt}); t += d;   // 150 words a minute
    }
    return out;
  }

  // ---------------------------------------------------------------- one reading, with its reliability
  // Reliability = the weakest of three checks, each scaled to [0, 1]:
  //   length    : words / 60;
  //   coverage  : rank of the share of scored words among parliamentary speeches of the same length / 20;
  //   stability : 20 % of words deleted at random, 20 draws; 90 % spread of the rank (worst of intensity
  //               and tone): <= 20 points -> 1, >= 60 points -> 0.
  const CACHE = new Map();
  function reading(text, lang) {
    const key = lang + "|" + text;
    if (CACHE.has(key)) return CACHE.get(key);
    const r = ENGINE.analyse(text, lang);
    let out;
    if (!r.segments.length) out = {r, p: null, rel: {score: 0, L: Math.min(1, r.words / 80), C: 0, S: 0, spread: null, weakest: "length"}};
    else {
      const b = ENGINE.refBin(lang, "all", r.words);
      const p = {a: ENGINE.percentile(b.arousal, r.arousal), v: ENGINE.percentile(b.valence, r.valence), cov: ENGINE.percentile(b.coverage, r.coverage),
        med: {arousal: b.arousal[50], valence: b.valence[50]}, bin: ENGINE.lenbin(r.words)};
      const nz = ENGINE.noise(text, lang, FIXED.noiseK, FIXED.noiseP);
      // Spread of the noisy readings in rank points: the rank is what the thresholds act on.
      const sp = ax => nz[ax][0] == null ? 100 : ENGINE.percentile(b[ax], nz[ax][1]) - ENGINE.percentile(b[ax], nz[ax][0]);
      const spread = Math.max(sp("arousal"), sp("valence"));
      const L = Math.min(1, r.words / 60), C = clamp(p.cov / 20, 0, 1), S = clamp((60 - spread) / 40, 0, 1);
      const m = Math.min(L, C, S), weakest = m === L ? "length" : m === C ? "coverage" : "stability";
      out = {r, p, rel: {score: Math.round(100 * m), L, C, S, spread, weakest}};
    }
    if (CACHE.size > 6000) CACHE.clear();
    CACHE.set(key, out);
    return out;
  }
  const WHY = {length: w => `only ${w} words`, coverage: () => "few words known to the model", stability: () => "reading unstable under noise"};
  const relWhy = x => WHY[x.rel.weakest](x.r.words);

  // Words that move a reading away from the parliamentary median, on one axis and in one direction.
  function drivers(x, ax, sign, k = 5) {
    if (!x || !x.p) return [];
    const agg = {};
    for (const e of x.r.events) { const d = e.weight * ((ax === "arousal" ? e.a : e.v) - x.p.med[ax]); agg[e.w] = (agg[e.w] || 0) + d; }
    return Object.entries(agg).filter(([, d]) => Math.sign(d) === sign).sort((a, b) => sign * (b[1] - a[1])).slice(0, k).map(([w]) => w);
  }

  // ---------------------------------------------------------------- the whole debate
  function build(cues, lang0, cfg0) {
    const cfg = Object.assign({}, DEFAULTS, cfg0 || {}), F = FIXED;
    const lang = lang0 === "auto" || !lang0 ? ENGINE.detectLang(cues.map(c => c.text).join(" ")).lang : lang0;
    // Speakers known in advance (a live script) keep their order and colour from the first second.
    const spks = [...new Set([...(cfg.spks || []), ...cues.map(c => c.spk)])], isMod = s => MOD.test(s);
    // Speaking turns: consecutive cues of one speaker, split above ~120 words at cue boundaries.
    const turns = [];
    for (const c of cues) {
      const last = turns[turns.length - 1], w = nWords(c.text);
      if (last && last.spk === c.spk && last.words + w <= 120) { last.text += " " + c.text; last.t1 = c.t1; last.words += w; }
      else turns.push({spk: c.spk, t0: c.t0, t1: c.t1, text: c.text, words: w});
    }
    for (const t of turns) Object.assign(t, reading(t.text, lang));
    // Live: the clock runs on after the last released word (a speaker slower than the release pace).
    const end = Math.max(cues.length ? Math.max(...cues.map(c => c.t1)) : 0, cfg.now || 0);
    // Debate temperature: everything said in the last window. Speaker reading: that speaker's most recent
    // cues, going back until about 40 words (or the window) are reached, so that a calm answer is not
    // drowned by an earlier outburst, and an outburst made of short replies is still read on enough words.
    const textIn = t => cues.filter(c => c.t1 > t - cfg.window && c.t0 <= t).map(c => c.text).join(" ");
    const spkText = (t, s) => { const mine = cues.filter(c => c.spk === s && c.t1 > t - cfg.window && c.t0 <= t); const out = []; let w = 0;
      for (let i = mine.length - 1; i >= 0 && w < F.spkWords; i--) { out.unshift(mine[i].text); w += nWords(mine[i].text); } return out.join(" "); };
    const steps = [], track = Object.fromEntries(spks.map(s => [s, {counter: 0, run0: null, alert: null}]));
    const spkAlerts = [], low = [];
    for (let t = F.step; t <= end + 0.01; t += F.step) {
      const g = reading(textIn(t), lang);
      // Turn changes between debaters only: the moderator handing over the floor is not an interruption.
      const recent = cues.filter(c => !isMod(c.spk) && c.t0 > t - F.rapidWin && c.t0 <= t);
      const changes = recent.reduce((a, c, i) => a + (i > 0 && c.spk !== recent[i - 1].spk ? 1 : 0), 0);
      const st = {t, words: g.r.words, a: g.p ? g.p.a : null, v: g.p ? g.p.v : null, rel: g.rel.score, x: g, changes, spk: {}};
      for (const s of spks) {
        const k = track[s];
        const active = cues.some(c => c.spk === s && c.t1 > t - F.active && c.t0 <= t);
        const txt = spkText(t, s), x = txt ? reading(txt, lang) : null;
        let state;
        if (isMod(s)) state = "moderation";
        else if (!active || !x) state = "silence";
        else if (!x.p || x.rel.score < cfg.rel) { state = "insuffisant"; if (x.p && x.p.a >= cfg.hot) low.push({spk: s, t, x}); }
        else if (x.p.a >= cfg.hot) {
          if (k.counter === 0) k.run0 = t - F.step;
          k.counter += F.step;
          state = k.counter >= cfg.hotFor ? "alerte" : "seuil";
          if (k.counter >= cfg.hotFor && !k.alert) {
            k.alert = {kind: "spk", spk: s, win: cfg.window, ta: t, t0: k.run0, t1: t, level: Math.round(x.p.a), rel: x.rel.score, x, changes, v: x.p.v};
            spkAlerts.push(k.alert);
          }
          if (k.alert) k.alert.t1 = t;
        } else if (x.p.a < cfg.hot - F.hyst) { k.counter = 0; k.alert = null; state = "calme"; }
        else state = k.counter >= cfg.hotFor ? "alerte" : k.counter > 0 ? "seuil" : "calme";
        st.spk[s] = {state, counter: k.counter, a: x && x.p ? x.p.a : null, v: x && x.p ? x.p.v : null, rel: x ? x.rel.score : null, x, active};
      }
      steps.push(st);
    }
    const D = {cues, turns, steps, end, lang, spks, isMod, cfg};
    D.alerts = alerts(D, spkAlerts, low);
    return D;
  }

  function episodes(steps, test) {
    const out = []; let cur = null;
    for (const x of steps) {
      if (test(x)) { if (!cur) cur = {t0: x.t - FIXED.step, t1: x.t, pts: []}; cur.t1 = x.t; cur.pts.push(x); }
      else if (cur) { out.push(cur); cur = null; }
    }
    if (cur) out.push(cur);
    return out;
  }
  function alerts(D, spkAlerts, low) {
    const {steps, cfg, cues} = D, F = FIXED, out = [];
    const peak = (e, k) => e.pts.reduce((m, x) => x[k] != null && (m == null || Math.abs(x[k] - 50) > Math.abs(m[k] - 50)) ? x : m, null);
    const who = (a, b) => { const s = {}; cues.filter(c => c.t1 > a && c.t0 < b && !D.isMod(c.spk)).forEach(c => s[c.spk] = (s[c.spk] || 0) + Math.min(c.t1, b) - Math.max(c.t0, a));
      return Object.entries(s).sort((x, y) => y[1] - x[1]).map(x => x[0]); };
    // Debate temperature: the text of the last window, all speakers together.
    for (const e of episodes(steps, x => x.a != null && x.a >= cfg.hot && x.rel >= cfg.rel)) {
      if (e.t1 - e.t0 < cfg.hotFor) continue;
      const p = peak(e, "a"), rapid = e.pts.some(x => x.changes >= F.rapidN);
      out.push({kind: "hot", t0: e.t0, t1: e.t1, ta: e.t0 + cfg.hotFor, level: Math.round(p.a), rel: p.rel, x: p.x, spks: who(e.t0 - cfg.window, e.t1), rapid});
    }
    for (const e of episodes(steps, x => x.v != null && x.v <= cfg.cold && x.rel >= cfg.rel)) {
      if (e.t1 - e.t0 < cfg.hotFor) continue;
      const p = peak(e, "v");
      out.push({kind: "cold", t0: e.t0, t1: e.t1, ta: e.t0 + cfg.hotFor, level: Math.round(p.v), rel: p.rel, x: p.x, spks: who(e.t0 - cfg.window, e.t1)});
    }
    // Interruptions: a turn-taking signal, independent of the lexicon, so no reliability gate.
    for (const e of episodes(steps, x => x.changes >= F.rapidN)) {
      out.push({kind: "rapid", t0: e.t0, t1: e.t1, ta: e.t0 + F.step, level: Math.max(...e.pts.map(x => x.changes)), spks: who(e.t0 - F.rapidWin, e.t1)});
    }
    for (const a of spkAlerts) out.push(a);
    // High readings that were NOT raised because the data was not reliable enough: shown, never acted on.
    for (const e of episodes(steps, x => x.a != null && x.a >= cfg.hot && x.rel < cfg.rel)) {
      if (e.t1 - e.t0 < cfg.hotFor) continue;
      const p = peak(e, "a");
      out.push({kind: "low", t0: e.t0, t1: e.t1, ta: e.t0 + cfg.hotFor, level: Math.round(p.a), rel: p.rel, x: p.x, spks: []});
    }
    const bySpk = {};
    for (const l of low) (bySpk[l.spk] = bySpk[l.spk] || []).push(l);
    for (const [s, arr] of Object.entries(bySpk)) {
      let run = [arr[0]];
      const flush = () => { if (run[run.length - 1].t - run[0].t + F.step >= cfg.hotFor) { const p = run.reduce((m, x) => x.x.p.a > m.x.p.a ? x : m);
        out.push({kind: "low", spk: s, t0: run[0].t - F.step, t1: run[run.length - 1].t, ta: run[0].t - F.step + cfg.hotFor, level: Math.round(p.x.p.a), rel: p.x.rel.score, x: p.x, spks: [s]}); } };
      for (let i = 1; i < arr.length; i++) { if (arr[i].t - arr[i - 1].t > F.step + 0.01) { flush(); run = []; } run.push(arr[i]); }
      flush();
    }
    const prio = {spk: 0, hot: 1, rapid: 2, cold: 3, low: 4};
    for (const a of out) a.words = a.x ? drivers(a.x, a.kind === "cold" ? "valence" : "arousal", a.kind === "cold" ? -1 : 1) : [];
    return out.sort((a, b) => a.ta - b.ta || prio[a.kind] - prio[b.kind]);
  }

  // One alert at a time for the moderator. Each alert stays on screen at least SHOW.min seconds, so it can be
  // read; the next one waits its turn, most important first (a named speaker, then the debate as a whole,
  // then turn-taking, then tone). An alert whose episode ended before its turn came is dropped; "very
  // negative tone" is folded into "the debate heats up" when both overlap; the same alert is not shown
  // again within SHOW.gap seconds. Returns [{a, from, to}], non-overlapping, in time order.
  const SHOW = {min: 12, gap: 45};
  function schedule(D) {
    const prio = {spk: 0, hot: 1, rapid: 2, cold: 3}, all = D.alerts.filter(a => a.kind !== "low");
    const hot = all.filter(a => a.kind === "hot");
    const pend = all.filter(a => !(a.kind === "cold" && hot.some(h => h.ta < a.t1 && a.ta < h.t1))).map(a => ({a, done: false}));
    const out = [], lastEnd = {}, key = a => a.kind + "|" + (a.spk || "");
    let t = 0;
    for (let guard = 0; guard < 500; guard++) {
      const ready = pend.filter(p => !p.done && p.a.ta <= t + 0.01);
      for (const p of ready) if (p.a.t1 < t - 0.01 || (lastEnd[key(p.a)] != null && t - lastEnd[key(p.a)] < SHOW.gap && p.a.t1 < lastEnd[key(p.a)] + SHOW.gap)) p.done = true;   // stale or repeated
      const live = ready.filter(p => !p.done).sort((x, y) => prio[x.a.kind] - prio[y.a.kind] || x.a.ta - y.a.ta);
      if (!live.length) { const nx = pend.filter(p => !p.done).map(p => p.a.ta).sort((x, y) => x - y)[0]; if (nx == null) break; t = Math.max(t, nx); continue; }
      const p = live[0], a = p.a; p.done = true;
      const start = Math.max(t, lastEnd[key(a)] != null ? lastEnd[key(a)] + SHOW.gap : 0);
      if (start > a.t1) continue;
      // Stays while its episode lasts, but gives way after SHOW.min seconds if another alert is waiting.
      const others = pend.filter(q => !q.done).map(q => q.a);
      let end = Math.max(start + SHOW.min, a.t1);
      for (const o of others) { const want = Math.max(o.ta, start + SHOW.min); if (want < end && o.t1 >= want) end = want; }
      out.push({a, from: start, to: end}); lastEnd[key(a)] = end; t = end;
    }
    return out;
  }

  // Fixed wording for each alert. The suggestion is addressed to the human moderator, never to the speakers.
  function describe(a, name) {
    const N = s => name(s), first = a.spks && a.spks[0] ? N(a.spks[0]) : "the speaker";
    if (a.kind === "spk") {
      const sugg = a.changes >= FIXED.rapidN ? `Stop the cross-talk: ask ${N(a.spk)} to let the other side answer, then give them 30 seconds.`
        : a.v != null && a.v <= 20 ? `Bring ${N(a.spk)} back to proposals rather than people: “What exactly do you propose?”`
        : `Ask ${N(a.spk)} for evidence: “Which figures or source are you relying on?”, and remind them of their remaining time.`;
      return {title: `Sustained intensity: ${N(a.spk)}`, text: `Their words of the last ${a.win} seconds have stayed above the intensity threshold for ${Math.round(a.ta - a.t0)} s (rank ${a.level}).`, sugg};
    }
    if (a.kind === "hot") return {title: "The debate heats up", text: `Debate intensity at rank ${a.level}.`,
      sugg: a.rapid ? `Restore turn-taking: let ${first} finish, then announce who speaks next and for how long.` : `Go back to the question and ask ${first} for a factual point.`};
    if (a.kind === "cold") return {title: "Very negative tone", text: `Debate tone at rank ${a.level}.`,
      sugg: "Refocus on proposals rather than people: ask each side what exactly they propose."};
    if (a.kind === "rapid") return {title: "Rapid exchanges", text: `${a.level} changes of speaker in ${FIXED.rapidWin} s: likely interruptions.`,
      sugg: "Remind everyone of the speaking-time rule and give the floor back to the person interrupted."};
    return {title: a.spk ? `Signal not retained: ${N(a.spk)}` : "Signal not retained", text: `Intensity at rank ${a.level}, but reliability ${a.rel}/100 (${relWhy(a.x)}): no flag.`, sugg: null};
  }

  // ---------------------------------------------------------------- shared rendering helpers
  const COLORS = ["var(--accent)", "var(--f-proc)", "var(--na)", "var(--ok)", "var(--warn)", "var(--f-addr)"];
  function namer(D, anon) {
    return s => { if (!anon()) return s; const i = D.spks.filter(x => !D.isMod(x)).indexOf(s); return D.isMod(s) ? "Moderator" : `Speaker ${String.fromCharCode(65 + Math.max(0, i))}`; };
  }
  const color = (D, s) => D.isMod(s) ? "var(--muted)" : COLORS[D.spks.filter(x => !D.isMod(x)).indexOf(s) % COLORS.length];
  const level = q => q == null ? "–" : q >= 90 ? "very heated" : q >= 80 ? "heated" : q >= 30 ? "usual" : q >= 10 ? "calm" : "very calm";
  const tone = q => q == null ? "–" : q < 10 ? "very negative" : q < 30 ? "negative" : q < 70 ? "usual" : q < 90 ? "positive" : "very positive";
  const relLab = (s, thr) => s == null ? "–" : s >= thr ? "reliable" : s >= thr / 2 ? "borderline" : "insufficient";

  // Timeline: speaker lanes, alert bands, intensity per turn, temperature, tone. Click to seek.
  function timeline(D, el, legendEl, name, onSeek, opts = {}) {
    const W = 960, l = 44, r = 10, lane = 18, h1 = 130, h2 = 46, gap = 16, H = lane + gap + h1 + gap + h2 + 24, x = t => l + (W - l - r) * t / D.end;
    const y1 = v => lane + gap + h1 * (1 - v / 100), y2 = v => lane + gap + h1 + gap + h2 * (1 - v / 100), cfg = D.cfg;
    let s = "";
    const shown = D.alerts.filter(a => a.kind !== "low" || opts.low);
    shown.forEach(a => { const k = ["spk", "hot", "rapid", "cold", "low"].indexOf(a.kind);
      if (a.kind !== "spk" && a.kind !== "low") s += `<rect x="${x(a.t0)}" width="${Math.max(3, x(a.t1) - x(a.t0))}" y="${lane + gap - 4}" height="${h1 + gap + h2 + 8}" class="al-${a.kind}"><title>${describe(a, name).title} · ${tfmt(a.t0)}–${tfmt(a.t1)}</title></rect>`;
      s += `<rect x="${x(a.kind === "spk" ? a.ta : a.t0)}" width="${Math.max(3, x(a.t1) - x(a.kind === "spk" ? a.ta : a.t0))}" y="${lane + 2 + 3 * k}" height="3" class="alb-${a.kind}"${a.kind === "spk" ? ` style="fill:${color(D, a.spk)}"` : ""}><title>${describe(a, name).title} · ${tfmt(a.ta)}</title></rect>`;
      if (a.kind === "spk") s += `<path d="M${x(a.ta) - 6},${lane + gap - 2} l6,9 l6,-9 z" style="fill:${color(D, a.spk)}" class="spkmark"><title>${describe(a, name).title} · ${tfmt(a.ta)}</title></path>`; });
    for (const c of D.cues) s += `<rect x="${x(c.t0)}" width="${Math.max(1, x(c.t1) - x(c.t0))}" y="0" height="${lane}" style="fill:${color(D, c.spk)}"><title>${esc(name(c.spk))} · ${tfmt(c.t0)}</title></rect>`;
    for (const v of [0, 50, 100]) s += `<line x1="${l}" x2="${W - r}" y1="${y1(v)}" y2="${y1(v)}" class="grid"></line><text x="${l - 6}" y="${y1(v) + 4}" text-anchor="end">${v}</text>`;
    s += `<line x1="${l}" x2="${W - r}" y1="${y1(cfg.hot)}" y2="${y1(cfg.hot)}" class="thr"></line><text x="${W - r}" y="${y1(cfg.hot) - 4}" text-anchor="end" class="thrl">threshold ${cfg.hot}</text>`;
    for (const t of D.turns) if (t.p) { const ok = t.rel.score >= cfg.rel;
      s += `<rect x="${x(t.t0) + 1}" width="${Math.max(1, x(t.t1) - x(t.t0) - 2)}" y="${y1(t.p.a)}" height="${y1(0) - y1(t.p.a)}" class="${ok ? "turn" : "turn short"}" style="--c:${color(D, t.spk)}"><title>${esc(name(t.spk))} · ${tfmt(t.t0)} · intensity ${Math.round(t.p.a)} · reliability ${t.rel.score}/100${ok ? "" : " (below threshold)"}</title></rect>`; }
    const line = (k, y, ok) => { let d = "", pen = false; for (const p of D.steps) { if (p[k] == null || !ok(p)) { pen = false; continue; } d += `${pen ? "L" : "M"}${x(p.t).toFixed(1)},${y(p[k]).toFixed(1)}`; pen = true; } return d; };
    s += `<path d="${line("a", y1, p => p.rel < cfg.rel)}" class="tline low"></path><path d="${line("a", y1, p => p.rel >= cfg.rel)}" class="tline"></path>`;
    s += `<line x1="${l}" x2="${W - r}" y1="${y2(50)}" y2="${y2(50)}" class="grid"></line><path d="${line("v", y2, () => true)}" class="vline"></path><text x="${l - 6}" y="${y2(50) + 4}" text-anchor="end">tone</text>`;
    const ticks = Math.max(30, Math.round(D.end / 6 / 30) * 30);
    for (let t = 0; t <= D.end; t += ticks) s += `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${tfmt(t)}</text>`;
    s += `<line class="cursor" x1="${l}" x2="${l}" y1="0" y2="${H - 18}"></line>`;
    el.innerHTML = `<svg class="tl" viewBox="0 0 ${W} ${H}" role="img" aria-label="Debate timeline">${s}<rect class="hit" x="${l}" y="0" width="${W - l - r}" height="${H}" fill="transparent"></rect></svg>`;
    el.querySelector(".hit").onclick = e => { const b = e.target.getBoundingClientRect(); onSeek(D.end * (e.clientX - b.left) / b.width); };
    el._x = x;
    if (legendEl) legendEl.innerHTML = D.spks.map(s => `<span><i style="background:${color(D, s)}"></i>${esc(name(s))}</span>`).join("") +
      '<span><i class="lg-spk">▾</i>sustained intensity</span><span><i class="lg-hot"></i>the debate heats up</span><span><i class="lg-cold"></i>very negative tone</span><span><i class="lg-rapid"></i>rapid exchanges</span>' +
      (opts.low ? '<span><i class="lg-low"></i>signal not retained (unreliable data)</span>' : "");
  }
  function moveCursor(el, t) { const c = el.querySelector(".cursor"); if (c && el._x) { const X = el._x(t); c.setAttribute("x1", X); c.setAttribute("x2", X); } }

  // Turn text with the scored words highlighted: blue pushes intensity up, orange pulls it down.
  function marked(t) {
    if (!t.p) return esc(t.text);
    let html = "", pos = 0; const txt = t.text, med = t.p.med.arousal;
    // Offsets come from ENGINE.analyse on the same string (apostrophes normalised to the same length).
    for (const e of t.r.events) {
      const d = e.a - med, a = Math.min(1, Math.abs(d) / 0.25);
      if (a < 0.35) continue;
      html += esc(txt.slice(pos, e.at)) + `<mark class="${d > 0 ? "up" : "dn"}" style="--a:${Math.round(a * 60)}%">${esc(txt.slice(e.at, e.at + e.len))}</mark>`;
      pos = e.at + e.len;
    }
    return html + esc(txt.slice(pos));
  }

  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } }
  function session(k, v) { try { if (v === undefined) return sessionStorage.getItem(k); sessionStorage.setItem(k, v); } catch (e) { return null; } }
  function loadCfg() { try { return Object.assign({}, DEFAULTS, JSON.parse(store("debate_cfg") || "{}")); } catch (e) { return Object.assign({}, DEFAULTS); } }
  function saveCfg(c) { store("debate_cfg", JSON.stringify(c)); }

  return {DEFAULTS, FIXED, SHOW, schedule, parseCues, parsePaste, parseScript, chunks, liveCues, toVtt, toSrt, reading, drivers, build, describe, relWhy, namer, color, level, tone, relLab, timeline, moveCursor, marked, tfmt,
    loadCfg, saveCfg, session, nWords};
})();
if (typeof module !== "undefined") module.exports = DEBATE;
