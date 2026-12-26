#!/usr/bin/env node
/**
 * Audit & microsecond benchmark for adel_padic.wasm (4-byte p-adic core vs Euclidean vs Hyperbolic)
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

async function main() {
  const wasmPath = path.join(__dirname, "..", "docs", "demo", "adel_padic.wasm");
  const wasmBytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;

  const coreHex = (w.init_padic_core() >>> 0).toString(16).padStart(8, "0");
  console.log(`WASM size  : ${wasmBytes.length} bytes (${(wasmBytes.length / 1024).toFixed(2)} KB)`);
  console.log(`4-byte core: 0x${coreHex} (2B compat + 2B spec = 4 bytes!)`);

  const out = new Float32Array(w.memory.buffer, w.get_stress_out_ptr(), 12);
  const depths = [5, 8, 14, 50];

  for (const D of depths) {
    const K = 16;
    w.run_stress_test(K, D, 1000, 2026 + D);

    const N = 2000;
    w.bench_padic(100, K, D);
    const tp0 = performance.now(); w.bench_padic(N, K, D); const usP = ((performance.now() - tp0) * 1000) / N;
    const te0 = performance.now(); w.bench_euclid(N, K, D); const usE = ((performance.now() - te0) * 1000) / N;
    const th0 = performance.now(); w.bench_hyper(N, K, D); const usH = ((performance.now() - th0) * 1000) / N;

    console.log(`\nDepth D=${D} (3^${D} = ${Math.pow(3, D).toExponential(2)} leaves, K=${K}, 1,000 queries):`);
    console.log(`  Adel p-adic (4 B)  | Acc=${out[0].toFixed(1)}% | Hall=${out[1].toFixed(1)}% | TrapPass=${out[2].toFixed(1)}% | ${usP.toFixed(2)} us/q`);
    console.log(`  Euclidean Attn     | Acc=${out[4].toFixed(1)}% | Hall=${out[5].toFixed(1)}% | TrapPass=${out[6].toFixed(1)}% | ${usE.toFixed(2)} us/q`);
    console.log(`  Hyperbolic B^2     | Acc=${out[8].toFixed(1)}% | Hall=${out[9].toFixed(1)}% | TrapPass=${out[10].toFixed(1)}% | ${usH.toFixed(2)} us/q`);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
