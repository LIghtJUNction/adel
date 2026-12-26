#!/usr/bin/env node
/**
 * Bit-exact verification & microsecond benchmark of adel_mnist.wasm + adel_mnist.bin
 * Run: node wasm/verify_wasm.js
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wasmBytes = fs.readFileSync(path.join(demoDir, "adel_mnist.wasm"));
  const modelBytes = fs.readFileSync(path.join(demoDir, "adel_mnist.bin"));
  const sampleBytes = fs.readFileSync(path.join(demoDir, "mnist_samples.bin"));

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;

  const modelPtr = w.get_model_buf_ptr();
  new Uint8Array(w.memory.buffer, modelPtr, modelBytes.length).set(modelBytes);
  const rc = w.init_model(modelBytes.length);
  if (rc !== 0) throw new Error(`init_model returned ${rc}`);

  const inp = new Float32Array(w.memory.buffer, w.get_input_ptr(), 784);
  const logits = new Float32Array(w.memory.buffer, w.get_logits_ptr(), 10);
  const probs = new Float32Array(w.memory.buffer, w.get_probs_ptr(), 10);
  const bilin = new Float32Array(w.memory.buffer, w.get_bilinear_ptr(), 25);
  const weyl = new Float32Array(w.memory.buffer, w.get_weyl_ptr(), 25);

  console.log(`WASM size  : ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Model size : ${modelBytes.length} bytes (${(modelBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Total size : ${wasmBytes.length + modelBytes.length} bytes (${((wasmBytes.length + modelBytes.length) / 1024).toFixed(2)} KB)`);

  let correct = 0;
  let maxIsoDrift = 0;
  const allLogits = [];

  for (let d = 0; d < 10; d++) {
    for (let i = 0; i < 784; i++) inp[i] = sampleBytes[d * 784 + i] / 255.0;
    const pred = w.infer();
    if (pred === d) correct++;
    allLogits.push(Array.from(logits));

    for (let b = 0; b < 5; b++) {
      let n1 = 0, n2 = 0;
      for (let k = 0; k < 5; k++) {
        n1 += bilin[b * 5 + k] ** 2;
        n2 += weyl[b * 5 + k] ** 2;
      }
      maxIsoDrift = Math.max(maxIsoDrift, Math.abs(Math.sqrt(n1) - Math.sqrt(n2)));
    }
    console.log(`  sample[${d}] -> pred=${pred} (conf=${(probs[pred] * 100).toFixed(2)}%)`);
  }

  // Benchmark 1000 forward passes inside WASM
  w.infer_bench(50); // warmup
  const t0 = performance.now();
  w.infer_bench(1000);
  const ms = performance.now() - t0;

  console.log(`Sample acc : ${correct}/10`);
  console.log(`SO(5)^5 max norm drift : ${maxIsoDrift.toExponential(2)}`);
  console.log(`WASM 1000x latency     : ${ms.toFixed(2)} ms (${(ms).toFixed(1)} us/infer)`);

  // Emit JSON logits if requested for Python cross-audit
  if (process.argv.includes("--json")) {
    console.log("JSON_LOGITS:" + JSON.stringify(allLogits));
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
