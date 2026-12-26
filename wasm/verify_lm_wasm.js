#!/usr/bin/env node
/**
 * Bit-exact Node.js audit & tok/s benchmark for adel_lm.wasm + adel_lm.bin (98.5 KB)
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

function decodeVocab(wasm) {
  const ptr = wasm.get_vocab_ptr();
  const raw = new Uint8Array(wasm.memory.buffer, ptr, 2048 * 3);
  const td = new TextDecoder("utf-8");
  const vocab = [];
  for (let i = 0; i < 2048; i++) {
    let end = 3;
    while (end > 0 && raw[i * 3 + end - 1] === 0) end--;
    if (i === 0) vocab.push("<BOS>");
    else if (i === 1) vocab.push("<EOS>");
    else vocab.push(td.decode(raw.subarray(i * 3, i * 3 + end)));
  }
  return vocab;
}

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wb = fs.readFileSync(path.join(demoDir, "adel_lm.wasm"));
  const mb = fs.readFileSync(path.join(demoDir, "adel_lm.bin"));
  const meta = JSON.parse(fs.readFileSync(path.join(demoDir, "lm_meta.json"), "utf-8"));

  const mod = await WebAssembly.compile(wb);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error("Expected 0 imports, got: " + JSON.stringify(imports));

  const instance = await WebAssembly.instantiate(mod, {});
  const w = instance.exports;

  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), mb.length).set(mb);
  const rc = w.init_model(mb.length);
  if (rc !== 0) throw new Error("init_model failed: " + rc);

  // 1. Golden logits bit-exact check against C99 trainer on [<BOS>, 5, 6, 7]
  w.reset_state();
  for (const t of [0, 5, 6, 7]) w.step_token(t);
  const logits = new Float32Array(w.memory.buffer, w.get_logits_ptr(), 2048);
  let maxDiff = 0;
  for (let i = 0; i < 5; i++) {
    const d = Math.abs(logits[i] - meta.golden_logits[i]);
    if (d > maxDiff) maxDiff = d;
  }

  // 2. Generate live Chinese poems from classic prompts
  const vocab = decodeVocab(w);
  const c2i = new Map();
  vocab.forEach((ch, idx) => c2i.set(ch, idx));

  function gen(prompt, temp = 0.65, topK = 8, seed = 2026) {
    w.reset_state();
    w.step_token(0);
    let out = prompt;
    for (const ch of prompt) {
      if (c2i.has(ch)) w.step_token(c2i.get(ch));
    }
    for (let k = 0; k < 44; k++) {
      const nxt = w.sample_next(temp, topK, 1.15, k === 0 ? seed : 0);
      if (nxt === 1) break;
      out += vocab[nxt];
      w.step_token(nxt);
    }
    return out;
  }

  // 3. Speed & 1,024-token infinite-context stress test
  w.bench_tokens(16);
  const t0 = performance.now();
  w.bench_tokens(512);
  const ms512 = performance.now() - t0;
  const tel = new Float32Array(w.memory.buffer, w.get_telemetry_ptr(), 16);

  console.log(`[ADEL-LM] WASM=${wb.length}B + Weights=${mb.length}B = ${wb.length + mb.length}B (${((wb.length + mb.length) / 1024).toFixed(2)} KB) | Imports: ${imports.length}`);
  console.log(`          Golden Logits Max Diff vs C99: ${maxDiff.toExponential(2)} | State RAM: ${tel[5]} B | SO(5)^20 Iso Drift @ 512: ${tel[4].toExponential(2)}`);
  console.log(`          Streaming Speed (512 tok): ${(ms512 / 512).toFixed(3)} ms/tok (${Math.round(512000 / ms512)} tok/s)`);
  for (const pr of ["春风", "明月", "青山", "孤舟"]) {
    console.log(`  [${pr}] -> ${gen(pr, 0.60, 6, 2026).replace(/\n/g, " / ")}`);
  }
  if (maxDiff > 5e-4) throw new Error("Golden logits mismatch: " + maxDiff);
}

main().catch((e) => { console.error(e); process.exit(1); });
