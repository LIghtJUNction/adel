#!/usr/bin/env node
/**
 * Audit & kHz benchmark for adel_drone.wasm (546 B) and adel_humanoid.wasm (582 B 3D Runner)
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
  const mod = await WebAssembly.compile(wb);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error("humanoid wasm has unexpected imports: " + JSON.stringify(imports));
  const instance = await WebAssembly.instantiate(mod, {});
  const w = instance.exports;
  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), mb.length).set(mb);
  if (w.init_model(mb.length) !== 0) throw new Error("humanoid init failed");

  const tel = new Float32Array(w.memory.buffer, w.get_telemetry_ptr(), 16);
  const env = new Float32Array(w.memory.buffer, w.get_env_ptr(), 3);

  // Test 1: 3.5 m/s curved sprint (250 steps = 5.0 s)
  env.set([0.0, 0.0, 0.0]);
  w.reset_sim();
  w.set_cmd(3.5, 0.0, 0.3);
  let sumSpd = 0, flightFrames = 0, fellSprint = 0;
  for (let t = 0; t < 250; t++) {
    w.step_sim(0, 0.02);
    if (t >= 50) sumSpd += tel[9];
    if (tel[15] > 0.5) flightFrames++;
    if (tel[12] > 0.5) fellSprint = 1;
  }
  const avgSprintSpd = sumSpd / 200;

  // Test 2: Mid-sprint 3D side tackle + 55 N crosswind: Adel (mode 0) vs Naive PD (mode 1)
  function runTackle(mode) {
    env.set([0.0, 55.0, 0.0]);
    w.reset_sim();
    w.set_cmd(3.2, 0.0, 0.0);
    let fell = 0, maxTilt = 0, sumV = 0;
    for (let t = 0; t < 250; t++) {
      if (t === 80) w.apply_tackle(0.0, 1.9, 0.0, -1.6);
      w.step_sim(mode, 0.02);
      maxTilt = Math.max(maxTilt, Math.abs(tel[7]), Math.abs(tel[8]));
      if (t >= 100) sumV += tel[9];
      if (tel[12] > 0.5) fell = 1;
    }
    return { fell, maxTiltDeg: maxTilt * 57.2958, avgSpd: sumV / 150 };
  }
  const resA = runTackle(0);
  const resPD = runTackle(1);

  w.set_cmd(3.5, 0.0, 0.0);
  w.bench_policy(1000);
  const t0 = performance.now(); w.bench_policy(100000);
  const us = ((performance.now() - t0) * 1000) / 100000;
  console.log(`[HUMANOID] WASM=${wb.length}B + Weights=${mb.length}B = ${wb.length + mb.length}B (${((wb.length + mb.length) / 1024).toFixed(2)} KB) | Imports: ${imports.length}`);
  console.log(`           Curved Sprint: ${avgSprintSpd.toFixed(2)} m/s (${(avgSprintSpd * 3.6).toFixed(1)} km/h), flight_frames=${flightFrames}/250, fell=${fellSprint}`);
  console.log(`           3D Tackle+55N Wind | Adel: fell=${resA.fell} (${resA.avgSpd.toFixed(2)} m/s, maxTilt=${resA.maxTiltDeg.toFixed(1)}deg) vs NaivePD: fell=${resPD.fell} (${resPD.avgSpd.toFixed(2)} m/s, maxTilt=${resPD.maxTiltDeg.toFixed(1)}deg)`);
  console.log(`           Speed: ${us.toFixed(3)} us/step (${Math.round(1000 / us)} kHz)`);
  if (fellSprint !== 0 || resA.fell !== 0) throw new Error("Adel 3D humanoid fell during verification!");
}

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  await checkDrone(demoDir);
  await checkHumanoid(demoDir);
}
main().catch((e) => { console.error(e); process.exit(1); });
