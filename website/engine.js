// Browser scoring engine for "lexicon-v1" models (see emotion_audit/lexicon_v1.py, the reference
// implementation). Everything runs locally: the analysed text never leaves the visitor's computer.
"use strict";
const ENGINE = (() => {
  const WORD = /[\p{L}\p{Nl}\p{No}]+/gu;
  const SENT = /[.!?;…]+|\n+|(?<![\p{L}\p{N}_])(?:mais|pourtant|cependant|however|although|but|nevertheless)(?![\p{L}\p{N}_])/giu;
  const REACTION = /\([^)]{0,240}(?:applaudissements|rires|protestations|applause|laughter|cheers|heckling|booing)[^)]{0,240}\)/giu;
  const STOP = {
    fr: "le la les des du de et est que qui une un pour pas dans nous vous je il elle ce cette sur avec sont mais plus ont été aux par au ne se en".split(" "),
    en: "the and is that of to in we you it for this are with not be have was on they our but as at by he she an or".split(" "),
  };
  // Address formulas and institution names, removed by the "placebo" check (FR, EN).
  const ADDRESS = /\b(?:monsieur|madame|mesdames|messieurs|mes chers|chers|chères|compatriotes|le président|la présidente|le premier ministre|la première ministre|mr|mrs|ms|madam|speaker|president|ladies and gentlemen|my fellow|fellow (?:americans|citizens)|honourable|honorable|gentleman|gentlewoman|right hon\w*|friends)\b/giu;
  let model = null, ref = null;

  function prep(m) {
    for (const L of Object.values(m.langs)) { L.neg = new Set(L.neg); L.intense = new Set(L.intense); L.down = new Set(L.down); }
    return m;
  }
  async function load(modelUrl, refUrl) {
    const [m, r] = await Promise.all([fetch(modelUrl).then(x => x.json()), fetch(refUrl).then(x => x.json())]);
    model = prep(m); ref = r; return {model, ref};
  }
  function detectLang(text) {
    const toks = (text.toLowerCase().match(WORD) || []);
    const c = {fr: 0, en: 0};
    for (const t of toks) { if (STOP.fr.includes(t)) c.fr++; if (STOP.en.includes(t)) c.en++; }
    const n = toks.length || 1, best = c.fr >= c.en ? "fr" : "en";
    return {lang: best, share: c[best] / n, other: c[best === "fr" ? "en" : "fr"] / n};
  }
  // Same result as lexicon_v1.analyse, plus character offsets of every scored word for highlighting.
  function analyse(text, lang, opts = {}) {
    const L = model.langs[lang], R = model.rules, drop = opts.drop || null;
    let s = String(text).replace(/’/g, "'");
    s = s.replace(REACTION, m => " ".repeat(m.length));
    const bounds = []; let last = 0;
    for (const m of s.matchAll(SENT)) { bounds.push([last, m.index]); last = m.index + m[0].length; }
    bounds.push([last, s.length]);
    const segs = [], events = []; let n = 0;
    for (const [a, b] of bounds) {
      const toks = [];
      for (const m of s.slice(a, b).matchAll(WORD)) toks.push({w: m[0].toLowerCase(), at: a + m.index, len: m[0].length});
      const kept = drop ? toks.filter(() => !drop()) : toks;
      n += kept.length;
      const ev = [];
      kept.forEach((t, i) => {
        const e = L.words[t.w]; if (!e) return;
        let [conf, v, ar] = e;
        const prev = kept.slice(Math.max(0, i - R.window), i).map(x => x.w);
        const ng = prev.some(x => L.neg.has(x)), up = prev.some(x => L.intense.has(x)), dn = prev.some(x => L.down.has(x));
        const fac = up ? R.up : dn ? R.down : 1;
        if (ng) v = R.neg * v;
        v = Math.min(1, Math.max(-1, v * fac)); ar = Math.min(1, Math.max(0, R.a0 + (ar - R.a0) * fac));
        ev.push({w: t.w, at: t.at, len: t.len, conf, v, a: ar, neg: ng, up, dn});
      });
      if (ev.length) {
        const cs = ev.reduce((x, e) => x + e.conf, 0);
        const sv = ev.reduce((x, e) => x + e.conf * e.v, 0) / cs, sa = ev.reduce((x, e) => x + e.conf * e.a, 0) / cs;
        segs.push({len: kept.length, v: sv, a: sa, at: a, end: b});
        ev.forEach(e => { e.segLen = kept.length; e.segConf = cs; events.push(e); });
      }
    }
    const out = {words: n, hits: events.length, coverage: events.length / Math.max(n, 1), events, segments: segs};
    if (!segs.length) return Object.assign(out, {valence: NaN, arousal: NaN});
    const W = segs.reduce((x, g) => x + g.len, 0);
    out.valence = segs.reduce((x, g) => x + g.len * g.v, 0) / W;
    out.arousal = segs.reduce((x, g) => x + g.len * g.a, 0) / W;
    // Weight of each scored word in the speech value: (segment length / total) * (conf / segment conf).
    events.forEach(e => { e.weight = (e.segLen / W) * (e.conf / e.segConf); });
    return out;
  }
  function lenbin(words) {
    const edges = ref.lenbins, names = ref.lenbin_names;
    for (let i = 0; i < edges.length; i++) if (words <= edges[i]) return names[i];
    return names[names.length - 1];
  }
  function refBin(lang, group, words) {
    const g = ref.langs[lang].groups[group] || ref.langs[lang].groups.all;
    return g.bins[lenbin(words)] || g.bins[ref.lenbin_names.filter(b => g.bins[b]).slice(-1)[0]];
  }
  function percentile(qs, x) {
    if (isNaN(x)) return NaN;
    if (x <= qs[0]) return 0; if (x >= qs[qs.length - 1]) return 100;
    let i = 1; while (qs[i] < x) i++;
    const lo = qs[i - 1], hi = qs[i];
    return (i - 1) + (hi > lo ? (x - lo) / (hi - lo) : 0.5);
  }
  function rng(seed) { let t = seed >>> 0; return () => { t += 0x6D2B79F5; let r = Math.imul(t ^ t >>> 15, 1 | t); r ^= r + Math.imul(r ^ r >>> 7, 61 | r); return ((r ^ r >>> 14) >>> 0) / 4294967296; }; }
  // Re-score with a share p of words removed at random, k times: how much does the reading move?
  function noise(text, lang, k = 40, p = 0.2, seed = 7) {
    const r = rng(seed), vs = [], as = [];
    for (let i = 0; i < k; i++) { const x = analyse(text, lang, {drop: () => r() < p}); if (!isNaN(x.valence)) { vs.push(x.valence); as.push(x.arousal); } }
    const q = (arr, t) => { const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(t * s.length))]; };
    return {valence: [q(vs, 0.05), q(vs, 0.95)], arousal: [q(as, 0.05), q(as, 0.95)], k: vs.length};
  }
  function withoutAddress(text) { return text.replace(ADDRESS, " "); }
  return {load, detectLang, analyse, lenbin, refBin, percentile, noise, withoutAddress, get model() { return model; }, get ref() { return ref; }};
})();
if (typeof module !== "undefined") module.exports = ENGINE;
