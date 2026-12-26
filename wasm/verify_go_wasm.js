#!/usr/bin/env node
/**
 * Audit & speed benchmark for adel_go.wasm + 5.26 KB adel_go.bin
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

const COLS = "ABCDEFGHJ";
const fmtMv = (mv) => (mv === 81 ? "PASS" : `${COLS[mv % 9]}${9 - Math.floor(mv / 9)}`);

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wasmBytes = fs.readFileSync(path.join(demoDir, "adel_go.wasm"));
  const modelBytes = fs.readFileSync(path.join(demoDir, "adel_go.bin"));

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), modelBytes.length).set(modelBytes);
  const rc = w.init_model(modelBytes.length);
  if (rc !== 0) throw new Error(`init_model failed: ${rc}`);

  console.log(`WASM size  : ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Model size : ${modelBytes.length} bytes (${(modelBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Total size : ${wasmBytes.length + modelBytes.length} bytes (${((wasmBytes.length + modelBytes.length) / 1024).toFixed(2)} KB)`);

  // Benchmark single neural eval
  w.bench_eval(20);
  const t0 = performance.now();
  w.bench_eval(200);
  const evalMs = (performance.now() - t0) / 200;
  console.log(`Single 9x9 Neural Eval: ${evalMs.toFixed(3)} ms (${(evalMs * 1000).toFixed(0)} us)`);

  // Play 6 opening self-play moves with 200 MCTS sims/move
  w.new_game(5.5);
  const opening = [];
  const tm0 = performance.now();
  for (let i = 0; i < 6; i++) {
    const mv = w.ai_move(200);
    opening.push(`${i % 2 === 0 ? "B" : "W"}:${fmtMv(mv)}(${(w.get_winrate() * 100).toFixed(1)}%)`);
  }
  const mctsMs = (performance.now() - tm0) / 6;
  console.log(`Opening (200 sims/mv) : ${opening.join("  ")}`);
  console.log(`Avg 200-sim MCTS move : ${mctsMs.toFixed(1)} ms (${Math.round(200 / (mctsMs / 1000))} sims/s)`);

  // Verify SO(5)^2 value-fiber exact isometry
  const vb = new Float32Array(w.memory.buffer, w.get_v_bilin_ptr(), 10);
  const vw = new Float32Array(w.memory.buffer, w.get_v_weyl_ptr(), 10);
  let maxDrift = 0;
  for (let b = 0; b < 2; b++) {
    let n1 = 0, n2 = 0;
    for (let d = 0; d < 5; d++) { n1 += vb[b * 5 + d] ** 2; n2 += vw[b * 5 + d] ** 2; }
    maxDrift = Math.max(maxDrift, Math.abs(Math.sqrt(n1) - Math.sqrt(n2)));
  }
  console.log(`SO(5)^2 Value Drift   : ${maxDrift.toExponential(2)}`);
}

main().catch((e) => { console.error(e); process.exit(1); });
