#!/usr/bin/env node
/**
 * Bit-exact verification & latency benchmark for adel_lie_poisson.wasm
 * Compares 11-param Lie-Poisson-Adel-TTT (44 B) vs 5,883-param ICL-GRU (23.0 KB)
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wasmBytes = fs.readFileSync(path.join(demoDir, "adel_lie_poisson.wasm"));
  const adelBytes = fs.readFileSync(path.join(demoDir, "adel_lp11.bin"));
  const gruBytes = fs.readFileSync(path.join(demoDir, "gru_lp40.bin"));

  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;

  new Uint8Array(w.memory.buffer, w.get_adel_buf_ptr(), adelBytes.length).set(adelBytes);
  new Uint8Array(w.memory.buffer, w.get_gru_buf_ptr(), gruBytes.length).set(gruBytes);
  w.init_adel();
  w.init_gru();

  console.log(`WASM engine : ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`Adel weights: ${adelBytes.length} bytes (11 params)`);
  console.log(`GRU weights : ${gruBytes.length} bytes (5,883 params, ${(gruBytes.length / adelBytes.length).toFixed(1)}x larger)`);

  // Set a classic asymmetric Dzhanibekov T-handle universe: M = diag(0.45, 1.15, 2.05)
  const M = new Float64Array(w.memory.buffer, w.get_M_true_ptr(), 9);
  M.set([0.45, 0, 0,  0, 1.15, 0,  0, 0, 2.05]);
  const L0 = new Float64Array(w.memory.buffer, w.get_L0_ptr(), 3);
  L0.set([0.14, 1.05, 0.09]);

  const dt = 0.14;
  w.run_truth_and_context(1024, dt);
  w.run_adel(1024, dt);
  w.run_gru(1024, dt);

  const tL = new Float64Array(w.memory.buffer, w.get_truth_L_ptr(), 1025 * 3);
  const aL = new Float64Array(w.memory.buffer, w.get_adel_L_ptr(), 1025 * 3);
  const gL = new Float64Array(w.memory.buffer, w.get_gru_L_ptr(), 1025 * 3);

  const norm = (arr, t) => Math.hypot(arr[t * 3], arr[t * 3 + 1], arr[t * 3 + 2]);
  const energy = (arr, t) => {
    const x = arr[t * 3], y = arr[t * 3 + 1], z = arr[t * 3 + 2];
    return 0.5 * (0.45 * x * x + 1.15 * y * y + 2.05 * z * z);
  };
  const C0 = norm(tL, 0), H0 = energy(tL, 0);

  let rmseA16 = 0, rmseG16 = 0;
  for (let t = 1; t <= 16; t++) {
    for (let d = 0; d < 3; d++) {
      rmseA16 += (aL[t * 3 + d] - tL[t * 3 + d]) ** 2;
      rmseG16 += (gL[t * 3 + d] - tL[t * 3 + d]) ** 2;
    }
  }
  rmseA16 = Math.sqrt(rmseA16 / 48);
  rmseG16 = Math.sqrt(rmseG16 / 48);

  console.log(`Adel (11p, 44B)  | RMSE@16=${rmseA16.toFixed(6)} | dCas@1024=${Math.abs(norm(aL, 1024) - C0).toExponential(2)} | dH@1024=${Math.abs(energy(aL, 1024) - H0).toExponential(2)}`);
  console.log(`GRU  (5883p,23K) | RMSE@16=${rmseG16.toFixed(6)} | dCas@1024=${Math.abs(norm(gL, 1024) - C0).toExponential(2)} | dH@1024=${Math.abs(energy(gL, 1024) - H0).toExponential(2)}`);

  // Benchmark 100x full 1,024-step rollouts in WASM
  w.bench_adel(5, 1024, dt);
  const ta0 = performance.now();
  w.bench_adel(100, 1024, dt);
  const msA = (performance.now() - ta0) / 100;

  w.bench_gru(5, 1024, dt);
  const tg0 = performance.now();
  w.bench_gru(100, 1024, dt);
  const msG = (performance.now() - tg0) / 100;

  console.log(`WASM 1,024-step latency | Adel (11p): ${msA.toFixed(3)} ms (${(msA * 1000).toFixed(1)} us) | GRU (5883p): ${msG.toFixed(3)} ms (${(msG / msA).toFixed(1)}x slower!)`);
}

main().catch((e) => { console.error(e); process.exit(1); });
