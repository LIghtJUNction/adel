#!/usr/bin/env node
/**
 * Bit-exact Node.js SHA-256 round-trip audit & MB/s benchmark for ALL 3 MODES of adel_zip.wasm
 *   - Mode 2: Adel-Hyper (R-Fiber LP2 + SWAR-64 LZ + 4-way 10-bit rANS)
 *   - Mode 1: Adel-Fast  (Lean-RAM Match-Skip + NLMS-8 R-Fiber)
 *   - Mode 0: Adel-Max   (10-Fiber FSM + NLMS-8 R-Fiber)
 */
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { performance } = require("perf_hooks");

function sha256(buf) { return crypto.createHash("sha256").update(buf).digest("hex").slice(0, 16); }

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wb = fs.readFileSync(path.join(demoDir, "adel_zip.wasm"));
  const mod = await WebAssembly.compile(wb);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error("Expected 0 imports, got: " + JSON.stringify(imports));

  const inst = await WebAssembly.instantiate(mod, {});
  const w = inst.exports;
  const inPtr = w.get_in_buf_ptr();
  const outPtr = w.get_out_buf_ptr();

  const benchDir = "/root/arithmetic-tensor-lab/zip_bench";
  const files = fs.readdirSync(benchDir).sort();
  console.log(`[ADEL-ZIP 3-MODE WASM] Binary=${wb.length}B (${(wb.length/1024).toFixed(2)} KB) | Imports: ${imports.length} | MaxIn: ${(w.get_max_in_bytes()/1024).toFixed(0)} KB`);

  const modes = [
    { id: 2, name: "Hyper", iters: 10 },
    { id: 1, name: "Fast",  iters: 1 },
    { id: 0, name: "Max",   iters: 1 },
  ];

  for (const m of modes) {
    let totRaw = 0, totCmp = 0, totMsC = 0, totMsD = 0;
    for (const fn of files) {
      const raw = fs.readFileSync(path.join(benchDir, fn));
      const hOrig = sha256(raw);
      totRaw += raw.length;

      new Uint8Array(w.memory.buffer, inPtr, raw.length).set(raw);
      let sz = w.compress_buf(raw.length, m.id); // warmup
      const t0 = performance.now();
      for (let it = 0; it < m.iters; it++) {
        new Uint8Array(w.memory.buffer, inPtr, raw.length).set(raw);
        sz = w.compress_buf(raw.length, m.id);
      }
      const msC = (performance.now() - t0) / m.iters;
      const cmp = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, sz));

      const t1 = performance.now();
      let decLen = 0;
      for (let it = 0; it < m.iters; it++) {
        new Uint8Array(w.memory.buffer, inPtr, sz).set(cmp);
        decLen = w.decompress_buf(sz);
      }
      const msD = (performance.now() - t1) / m.iters;
      const rec = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, decLen));
      if (decLen !== raw.length || sha256(rec) !== hOrig) throw new Error(`${m.name} mismatch on ${fn}`);
      totCmp += sz; totMsC += msC; totMsD += msD;
    }
    console.log(`  [${m.name.padEnd(5)}] ${totRaw} -> ${totCmp} B (${(totCmp/totRaw*100).toFixed(1)}%, ${(totRaw/totCmp).toFixed(2)}x) | Comp ${(totRaw/1e3/totMsC).toFixed(1)} MB/s | Dec ${(totRaw/1e3/totMsD).toFixed(1)} MB/s | 5/5 SHA-256 OK`);
  }
}
main().catch(e => { console.error(e); process.exit(1); });
