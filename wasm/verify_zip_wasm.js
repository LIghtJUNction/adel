#!/usr/bin/env node
/**
 * Bit-exact Node.js SHA-256 round-trip audit & MB/s benchmark for adel_zip.wasm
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
  const telPtr = w.get_telemetry_ptr();

  const benchDir = "/root/arithmetic-tensor-lab/zip_bench";
  const files = fs.readdirSync(benchDir).sort();
  console.log(`[ADEL-ZIP WASM] Binary=${wb.length}B (${(wb.length/1024).toFixed(2)} KB) | Imports: ${imports.length} | MaxIn: ${(w.get_max_in_bytes()/1024).toFixed(0)} KB`);

  let totRaw = 0, totTurbo = 0, totMax = 0, msTurbo = 0, msMax = 0;
  for (const fn of files) {
    const raw = fs.readFileSync(path.join(benchDir, fn));
    const hOrig = sha256(raw);
    totRaw += raw.length;

    // Turbo
    new Uint8Array(w.memory.buffer, inPtr, raw.length).set(raw);
    const t0 = performance.now();
    const szT = w.compress_buf(raw.length, 1);
    const dtT = performance.now() - t0;
    const cmpT = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, szT));
    new Uint8Array(w.memory.buffer, inPtr, szT).set(cmpT);
    const decT = w.decompress_buf(szT);
    const recT = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, decT));
    if (decT !== raw.length || sha256(recT) !== hOrig) throw new Error("Turbo mismatch on " + fn);

    // Max
    new Uint8Array(w.memory.buffer, inPtr, raw.length).set(raw);
    const t1 = performance.now();
    const szM = w.compress_buf(raw.length, 0);
    const dtM = performance.now() - t1;
    const tel = new Float32Array(w.memory.buffer, telPtr, 16);
    const cmpM = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, szM));
    new Uint8Array(w.memory.buffer, inPtr, szM).set(cmpM);
    const decM = w.decompress_buf(szM);
    const recM = Buffer.from(new Uint8Array(w.memory.buffer, outPtr, decM));
    if (decM !== raw.length || sha256(recM) !== hOrig) throw new Error("Max mismatch on " + fn);

    totTurbo += szT; totMax += szM; msTurbo += dtT; msMax += dtM;
    console.log(`  ${fn.padEnd(24)} ${String(raw.length).padStart(7)} -> Turbo ${String(szT).padStart(6)} (${(szT/raw.length*100).toFixed(1)}%, ${(raw.length/1e3/dtT).toFixed(2)} MB/s) | Max ${String(szM).padStart(6)} (${(szM/raw.length*100).toFixed(1)}%, ${(raw.length/1e3/dtM).toFixed(2)} MB/s) | R=${tel[0]} SHA256=${hOrig} OK`);
  }
  console.log(`  TOTAL                    ${String(totRaw).padStart(7)} -> Turbo ${String(totTurbo).padStart(6)} (${(totTurbo/totRaw*100).toFixed(1)}%, ${(totRaw/1e3/msTurbo).toFixed(2)} MB/s) | Max ${String(totMax).padStart(6)} (${(totMax/totRaw*100).toFixed(1)}%, ${(totRaw/1e3/msMax).toFixed(2)} MB/s)`);
}
main().catch(e => { console.error(e); process.exit(1); });
