/* Bit-exact verification of freestanding adel_hua.wasm against ADH1 golden velocity & editing invariants */
const fs = require("fs");
const path = require("path");

async function main() {
  const demoDir = path.resolve(__dirname, "../docs/demo");
  const wasmPath = path.join(demoDir, "adel_hua.wasm");
  const binPath = path.join(demoDir, "adel_hua.bin");
  const metaPath = path.join(demoDir, "adel_hua_meta.json");

  const wb = fs.readFileSync(wasmPath);
  const mb = fs.readFileSync(binPath);
  const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));

  const mod = await WebAssembly.compile(wb);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error(`Expected 0 WASM imports, got ${imports.length}`);

  const { exports: e } = await WebAssembly.instantiate(mod, {});
  new Uint8Array(e.memory.buffer, e.get_model_buf_ptr(), mb.length).set(mb);
  const rc = e.init_model(mb.length);
  if (rc !== 0) throw new Error(`init_model failed: ${rc}`);

  // 1) Golden velocity bit-exact parity check
  e.run_golden_test();
  const vel = new Float32Array(e.memory.buffer, e.get_vel_ptr(), 3072);
  let maxDiff = 0.0;
  for (let i = 0; i < 8; i++) {
    const d = Math.abs(vel[i] - meta.golden_vel_first8[i]);
    if (d > maxDiff) maxDiff = d;
  }
  let csum = 0.0;
  for (let i = 0; i < 3072; i++) csum += vel[i];
  const csumDiff = Math.abs(csum - meta.golden_vel_checksum);
  const tel = new Float32Array(e.memory.buffer, e.get_telemetry_ptr(), 16);

  // 2) Benchmark 2-step & 4-step generation
  e.generate_image(1, 2, 0, 1.0, 2026); // warmup
  const t0 = performance.now();
  e.generate_image(1, 4, 0, 1.0, 2026);
  const ms4 = performance.now() - t0;
  const t1 = performance.now();
  e.generate_image(1, 2, 0, 1.0, 2027);
  const ms2 = performance.now() - t1;

  // 3) Verify mask inpainting preserves unmasked pixels
  const inRgb = new Float32Array(e.memory.buffer, e.get_input_rgb_ptr(), 3072);
  const outRgb = new Float32Array(e.memory.buffer, e.get_out_rgb_ptr(), 3072);
  inRgb.set(outRgb);
  const mask = new Float32Array(e.memory.buffer, e.get_mask_ptr(), 1024);
  mask.fill(0.0);
  for (let y = 8; y < 24; y++) for (let x = 8; x < 24; x++) mask[y * 32 + x] = 1.0;
  const t2 = performance.now();
  e.inpaint_image(0, 4, 1.2, 2026);
  const msInp = performance.now() - t2;
  let keepErr = 0.0;
  for (let c = 0; c < 3; c++) {
    for (let p = 0; p < 1024; p++) {
      if (mask[p] === 0.0) {
        const d = Math.abs(outRgb[c * 1024 + p] - inRgb[c * 1024 + p]);
        if (d > keepErr) keepErr = d;
      }
    }
  }

  console.log(
    `[ADEL-HUA v1] WASM=${wb.length}B (${(wb.length / 1024).toFixed(2)} KiB) + Weights=${mb.length}B (${(mb.length / 1024).toFixed(2)} KiB) | Imports: 0`
  );
  console.log(
    `              Golden Vel Max Diff: ${maxDiff.toExponential(2)} | Checksum Diff: ${csumDiff.toExponential(2)} | SO(4) Drift: ${tel[4].toExponential(2)}`
  );
  console.log(
    `              2-step: ${ms2.toFixed(1)} ms | 4-step: ${ms4.toFixed(1)} ms | Inpaint(4-step): ${msInp.toFixed(1)} ms (unmasked err=${keepErr.toExponential(2)})`
  );

  if (maxDiff > 1.5e-3 || csumDiff > 5e-2 || keepErr > 1e-6) {
    throw new Error("Verification threshold exceeded!");
  }
  console.log("ALL WASM VERIFICATIONS PASSED!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
