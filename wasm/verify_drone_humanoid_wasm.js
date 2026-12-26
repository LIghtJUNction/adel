#!/usr/bin/env node
/**
 * Audit & kHz benchmark for adel_drone.wasm (546 B) and adel_humanoid.wasm (540 B)
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

async function checkDrone(demoDir) {
  const wb = fs.readFileSync(path.join(demoDir, "adel_drone.wasm"));
  const mb = fs.readFileSync(path.join(demoDir, "adel_drone.bin"));
  const { instance } = await WebAssembly.instantiate(wb, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), mb.length).set(mb);
  if (w.init_model(mb.length) !== 0) throw new Error("drone init failed");

  const st = new Float32Array(w.memory.buffer, w.get_state_ptr(), 10);
  const env = new Float32Array(w.memory.buffer, w.get_env_ptr(), 7);
  // Test: +55 deg roll slap + 3.2 N crosswind + target (1.2, 2.0)
  env.set([1.2, 2.0, 1.0, 3.2, 0.5, 1.0, 9.81]);
  w.set_state(-0.5, 1.4, 0, 0, 0.96, 0);
  for (let t = 0; t < 250; t++) w.step_sim(0, 0.02);
  const errA = Math.hypot(st[0] - 1.2, st[1] - 2.0);

  w.set_state(-0.5, 1.4, 0, 0, 0.96, 0);
  for (let t = 0; t < 250; t++) w.step_sim(1, 0.02);
  const errPD = Math.hypot(st[0] - 1.2, st[1] - 2.0);

  w.bench_policy(1000);
  const t0 = performance.now(); w.bench_policy(100000);
  const us = ((performance.now() - t0) * 1000) / 100000;
  console.log(`[DRONE]    WASM=${wb.length}B + Weights=${mb.length}B = ${wb.length + mb.length}B (${((wb.length + mb.length) / 1024).toFixed(2)} KB)`);
  console.log(`           Storm+55deg Roll Err | Adel: ${errA.toFixed(3)}m vs LinearPD: ${errPD.toFixed(3)}m | Speed: ${us.toFixed(3)} us/step (${Math.round(1000 / us)} kHz)`);
}

async function checkHumanoid(demoDir) {
  const wb = fs.readFileSync(path.join(demoDir, "adel_humanoid.wasm"));
  const mb = fs.readFileSync(path.join(demoDir, "adel_humanoid.bin"));
  const { instance } = await WebAssembly.instantiate(wb, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), mb.length).set(mb);
  if (w.init_model(mb.length) !== 0) throw new Error("humanoid init failed");

  const st = new Float32Array(w.memory.buffer, w.get_state_ptr(), 10);
  const env = new Float32Array(w.memory.buffer, w.get_env_ptr(), 3);
  // Test: 240 N heavy chest shove + earthquake
  env.set([25.0, 1.0, 0.0]);
  w.set_state(0, 0, 0, 0);
  w.apply_shove(240.0, 8);
  let maxQ1A = 0;
  for (let t = 0; t < 250; t++) { w.step_sim(0, 0.02); maxQ1A = Math.max(maxQ1A, Math.abs(st[0])); }

  w.set_state(0, 0, 0, 0);
  w.apply_shove(240.0, 8);
  let maxQ1PD = 0;
  for (let t = 0; t < 250; t++) { w.step_sim(1, 0.02); maxQ1PD = Math.max(maxQ1PD, Math.abs(st[0])); }

  w.bench_policy(1000);
  const t0 = performance.now(); w.bench_policy(100000);
  const us = ((performance.now() - t0) * 1000) / 100000;
  console.log(`[HUMANOID] WASM=${wb.length}B + Weights=${mb.length}B = ${wb.length + mb.length}B (${((wb.length + mb.length) / 1024).toFixed(2)} KB)`);
  console.log(`           240N Shove+Quake max|q1| | Adel: ${(maxQ1A * 57.3).toFixed(1)} deg vs StiffPD: ${(maxQ1PD * 57.3).toFixed(1)} deg | Speed: ${us.toFixed(3)} us/step (${Math.round(1000 / us)} kHz)`);
}

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  await checkDrone(demoDir);
  await checkHumanoid(demoDir);
}
main().catch((e) => { console.error(e); process.exit(1); });
