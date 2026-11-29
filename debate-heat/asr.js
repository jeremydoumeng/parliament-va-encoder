// Transcription of a recorded video or audio file, in the browser. The sound track is decoded, cut at pauses
// into passages of 4 to 8 seconds, and each passage goes to the Whisper worker (asr_worker.js). Passages come
// back one by one, so the analysis can start, and the video can play, before the whole file is transcribed.
"use strict";
const ASR = (() => {
  const RATE = 16000, QUIET = 0.012, SILENT = 0.006;
  // Sentences Whisper tends to invent on silence, music or noise: never passed on.
  const GHOST = /sous-?titr|amara\.org|merci d'avoir regard|abonnez-vous|thanks? for watching|subscribe|^\W*(merci|thank you|you)?\W*$/i;
  const rms = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s / Math.max(1, a.length)); };

  // opts: {model, lang ("french" | "english" | null), signal: {cancelled}, onStatus(text),
  //        onSegment({t0, t1, text}), onProgress({done, total, eta, speed, upTo})}. Resolves to [{t0, t1, text}].
  async function transcribeFile(file, opts) {
    opts.onStatus("Reading the sound track…");
    const AC = window.AudioContext || window.webkitAudioContext, tmp = new AC();
    let decoded;
    try { decoded = await tmp.decodeAudioData(await file.arrayBuffer()); }
    catch (e) { throw new Error("The sound track of this file could not be read (try .mp4, .webm, .mp3 or .wav)."); }
    finally { tmp.close(); }
    const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * RATE), RATE), src = off.createBufferSource();
    src.buffer = decoded; src.connect(off.destination); src.start();
    const pcm = (await off.startRendering()).getChannelData(0);
    const F = RATE / 10, segs = []; let a = 0;   // 100 ms frames; cut at a pause after 4 s, always at 8 s
    for (let i = 0; i + F <= pcm.length; i += F) {
      const d = (i + F - a) / RATE, quiet = rms(pcm.subarray(i, i + F)) < QUIET;
      if (d >= 8 || (d >= 4 && quiet)) { segs.push([a, i + F]); a = i + F; }
    }
    if (pcm.length - a > RATE * 0.6) segs.push([a, pcm.length]);
    const todo = segs.filter(([x, y]) => rms(pcm.subarray(x, y)) >= SILENT);
    if (!todo.length) throw new Error("No speech detected in this file.");
    opts.onStatus("Loading the speech-to-text model (once, then cached by the browser)…");
    const w = new Worker("asr_worker.js", {type: "module"}), out = [];
    const ask = (msg, transfer) => new Promise((res, rej) => {
      w.onerror = () => rej(new Error("The speech-to-text model could not be loaded (network or browser)."));
      w.onmessage = e => { const m = e.data;
        if (m.type === "progress") opts.onStatus(`Loading the speech-to-text model: ${m.pct} %`);
        else if (m.type === "error") rej(new Error("Transcription failed: " + m.message)); else res(m); };
      w.postMessage(msg, transfer || []); });
    try {
      try { await ask({type: "load", model: opts.model, lang: opts.lang, device: navigator.gpu ? "webgpu" : "wasm"}); }
      catch (e) { if (!navigator.gpu) throw e; await ask({type: "load", model: opts.model, lang: opts.lang, device: "wasm"}); }
      const t0 = performance.now(); let audioDone = 0; const audioAll = todo.reduce((n, [x, y]) => n + y - x, 0);
      for (let i = 0; i < todo.length; i++) {
        if (opts.signal && opts.signal.cancelled) throw new Error("Transcription cancelled.");
        const [x, y] = todo[i], audio = pcm.slice(x, y), m = await ask({type: "audio", id: i, audio}, [audio.buffer]);
        if (m.text && !GHOST.test(m.text)) { const g = {t0: x / RATE, t1: y / RATE, text: m.text.replace(/\s+/g, " ")}; out.push(g); opts.onSegment && opts.onSegment(g); }
        audioDone += y - x;
        const el = (performance.now() - t0) / 1000, speed = (audioDone / RATE) / Math.max(el, 0.001);
        opts.onProgress && opts.onProgress({done: i + 1, total: todo.length, speed, eta: (audioAll - audioDone) / RATE / Math.max(speed, 0.01), upTo: y / RATE});
      }
    } finally { w.terminate(); }
    return out;
  }
  return {transcribeFile};
})();
