const fs = require("fs");
(async () => {
  const wasmBytes = fs.readFileSync("/tmp/adel-amk3/docs/demo/adel_amk3.wasm");
  const modelBytes = fs.readFileSync("/home/lightjunction/adel-train/mke_compact_v3/amk3_full.bin");
  const manifest = JSON.parse(fs.readFileSync("/home/lightjunction/adel-train/amk3_dist/amk3_manifest.json", "utf8"));
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), modelBytes.length).set(modelBytes);
  const rc = w.init_model(modelBytes.length);
  console.log("init_model rc =", rc, "| bytes =", modelBytes.length);
  if (rc !== 0) process.exit(1);
  w.reset_state();
  const gp = manifest.golden_prompt;
  for (let i = 0; i < gp.length; i++) w.step_token(gp[i], i === gp.length - 1 ? 1 : 0);
  const lg = new Float32Array(w.memory.buffer, w.get_logits_ptr(), manifest.vocab_size);
  let maxDiff = 0;
  for (let j = 0; j < manifest.golden_logits.length; j++) {
    maxDiff = Math.max(maxDiff, Math.abs(lg[j] - manifest.golden_logits[j]));
  }
  console.log("Golden logits WASM:", Array.from(lg.slice(0, 5)).map(x => Number(x.toFixed(6))));
  console.log("Golden logits Py  :", manifest.golden_logits);
  console.log("Max diff:", maxDiff.toExponential(3));
  if (maxDiff > 1e-3) process.exit(2);

  w.reset_state();
  const t0 = performance.now();
  let tok = 10;
  for (let s = 0; s < 30; s++) {
    w.step_token(tok, 1);
    tok = w.sample_next(0.7, 40, 0.9, 1.1, s === 0 ? 42 : 0, 2, 0, 0);
  }
  const dt = performance.now() - t0;
  console.log(`30 tok in ${dt.toFixed(1)} ms (${(dt/30).toFixed(1)} ms/tok = ${(30000/dt).toFixed(2)} tok/s)`);
})();
