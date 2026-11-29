// Speech-to-text worker. Whisper (a pre-trained model, allowed for Task 2 only by a written exemption from the
// organisers; never used for the leaderboard) runs here, in the browser: the audio never leaves the computer.
// The text it returns is then scored by the team's own lexicon, which is not pre-trained.
import {pipeline, env} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5";
env.allowLocalModels = false;
let asr = null, lang = null;
self.onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === "load") {
      lang = m.lang || null;   // null: Whisper detects the language
      const progress = p => { if (p.status === "progress" && p.file && /onnx/.test(p.file)) self.postMessage({type: "progress", pct: Math.round(p.progress || 0)}); };
      const gpu = m.device === "webgpu";
      asr = await pipeline("automatic-speech-recognition", m.model, {device: gpu ? "webgpu" : "wasm",
        dtype: gpu ? {encoder_model: "fp32", decoder_model_merged: "q4"} : "q8", progress_callback: progress});
      self.postMessage({type: "ready", device: gpu ? "webgpu" : "wasm"});
    } else if (m.type === "audio") {
      const t = performance.now(), o = {task: "transcribe", chunk_length_s: 30};
      if (lang) o.language = lang;
      const out = await asr(m.audio, o);
      self.postMessage({type: "text", id: m.id, text: (out.text || "").trim(), ms: Math.round(performance.now() - t)});
    }
  } catch (err) { self.postMessage({type: "error", id: m.id, stage: m.type, message: String(err && err.message || err)}); }
};
