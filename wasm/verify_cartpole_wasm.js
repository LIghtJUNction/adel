#!/usr/bin/env node
/**
 * Audit & microsecond benchmark for adel_cartpole.wasm + 528-byte adel_cartpole.bin
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wasmBytes = fs.readFileSync(path.join(demoDir, "adel_cartpole.wasm"));
  const modelBytes = fs.readFileSync(path.join(demoDir, "adel_cartpole.bin"));

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), modelBytes.length).set(modelBytes);
  const rc = w.init_model(modelBytes.length);
  if (rc !== 0) throw new Error(`init_model failed: ${rc}`);

  const st = new Float32Array(w.memory.buffer, w.get_state_ptr(), 6);
  console.log(`WASM size  : ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Model size : ${modelBytes.length} bytes (${(modelBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Total size : ${wasmBytes.length + modelBytes.length} bytes (${((wasmBytes.length + modelBytes.length) / 1024).toFixed(2)} KB)`);

  // Test 1: Bottom swing-up from theta = pi
  w.set_state(0.0, 0.0, Math.PI, 0.0);
  for (let t = 0; t < 350; t++) w.step_sim(0, 0.02);
  console.log(`Adel Bottom Swing-Up (7s): cos(theta)=${Math.cos(st[2]).toFixed(4)}, x=${st[0].toFixed(3)}m`);

  // Test 2: Heavy kick from upright (+7.0 rad/s!)
  w.set_state(0.0, 0.0, 0.02, 0.0);
  for (let t = 0; t < 50; t++) w.step_sim(0, 0.02);
  w.apply_impulse(0.0, 7.0);
  for (let t = 0; t < 250; t++) w.step_sim(0, 0.02);
  console.log(`Adel +7 rad/s Heavy Kick : cos(theta)=${Math.cos(st[2]).toFixed(4)}, x=${st[0].toFixed(3)}m`);

  // Compare Linear LQR on Bottom Swing-Up
  w.set_state(0.0, 0.0, Math.PI, 0.0);
  for (let t = 0; t < 350; t++) w.step_sim(1, 0.02);
  console.log(`LQR  Bottom Swing-Up (7s): cos(theta)=${Math.cos(st[2]).toFixed(4)}, x=${st[0].toFixed(3)}m`);

  // Benchmark 100,000 neural control steps in WASM
  w.bench_policy(1000);
  const t0 = performance.now();
  w.bench_policy(100000);
  const ms = performance.now() - t0;
  const us = (ms * 1000) / 100000;
  console.log(`WASM Control Loop Speed  : ${us.toFixed(3)} us/step (${(1e6 / us / 1000).toFixed(0)} kHz!)`);
}

main().catch((e) => { console.error(e); process.exit(1); });
