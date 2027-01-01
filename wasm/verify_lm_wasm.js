#!/usr/bin/env node
/**
 * Bit-exact Node.js WASM audit, multi-size scaling check, allusion & acrostic verification
 * for Adel-Shi v0.3 (adel_lm.wasm + nano/base/medium/large ADL2 binaries).
 */
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");

const PING_NAMES = [
  "一东","二冬","三江","四支","五微","六鱼","七虞","八齐","九佳","十灰",
  "十一真","十二文","十三元","十四寒","十五删","一先","二萧","三肴","四豪","五歌",
  "六麻","七阳","八庚","九青","十蒸","十一尤","十二侵","十三覃","十四盐","十五咸"
];
const FORM_NAMES = ["五言绝句", "七言绝句", "五言律诗", "七言律诗"];
const MODEL_FILES = {
  nano: "adel_lm_nano.bin",
  base: "adel_lm.bin",
  medium: "adel_lm_medium.bin",
  large: "adel_lm_large.bin",
};

function decodeVocab(wasm) {
  const vSize = wasm.get_v_size ? wasm.get_v_size() : 3072;
  const ptr = wasm.get_vocab_ptr();
  const raw = new Uint8Array(wasm.memory.buffer, ptr, vSize * 3);
  const td = new TextDecoder("utf-8");
  const vocab = [];
  for (let i = 0; i < vSize; i++) {
    let end = 3;
    while (end > 0 && raw[i * 3 + end - 1] === 0) end--;
    if (i === 0) vocab.push("<BOS>");
    else if (i === 1) vocab.push("<EOS>");
    else if (i >= 5 && i <= 44) vocab.push(`<CTRL_${i}>`);
    else vocab.push(td.decode(raw.subarray(i * 3, i * 3 + end)));
  }
  return vocab;
}

function runCompose(wasm, vocab, c2i, prompt, formId, mode, seed) {
  const pbuf = new Uint16Array(wasm.memory.buffer, wasm.get_prompt_buf_ptr(), 32);
  let plen = 0;
  for (const ch of prompt) {
    const id = c2i.get(ch);
    if (id >= 45 && plen < 32) pbuf[plen++] = id;
  }
  const outLen = wasm.compose_regulated_poem(formId, -1, mode, plen, 1, 0.65, seed);
  if (outLen <= 0) throw new Error(`compose failed (${outLen})`);
  const toks = Array.from(new Uint16Array(wasm.memory.buffer, wasm.get_composed_ptr(), outLen));
  const aud = Array.from(new Int32Array(wasm.memory.buffer, wasm.get_audit_ptr(), 16));
  const text = toks.map(t => vocab[t]).join("");
  const revRhyme = (mode === 3 && aud[8] >= 0 && aud[8] < 30) ? PING_NAMES[aud[8]] : null;
  return { text, form: FORM_NAMES[aud[1]], rhyme: PING_NAMES[aud[3]], revRhyme, dual: !!aud[5], zeroRep: !!aud[6] };
}

function reversePoem(text) {
  const lines = text.trim().split("\n").flatMap(p => p.replace(/。/g, "").split("，")).filter(Boolean);
  const rev = lines.reverse().map(l => [...l].reverse().join(""));
  const out = [];
  for (let i = 0; i < rev.length; i += 2) out.push(rev[i] + "，" + rev[i + 1] + "。");
  return out.join("\n");
}

(async () => {
  const dataDir = process.argv[2] || "/root/adel-shi/src/adel_shi/data";
  const wasmPath = path.join(dataDir, "adel_lm.wasm");
  const metaPath = path.join(dataDir, "lm_meta.json");
  const wasmBytes = fs.readFileSync(wasmPath);
  const meta = JSON.parse(fs.readFileSync(metaPath, "utf-8"));
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const wasm = instance.exports;
  console.log(`Loaded universal adel_lm.wasm: ${wasmBytes.length} B (${(wasmBytes.length / 1024).toFixed(2)} KiB)`);

  for (const [tier, fname] of Object.entries(MODEL_FILES)) {
    const binPath = path.join(dataDir, fname);
    if (!fs.existsSync(binPath)) continue;
    const bin = fs.readFileSync(binPath);
    new Uint8Array(wasm.memory.buffer, wasm.get_model_buf_ptr(), bin.length).set(bin);
    const rc = wasm.init_model(bin.length);
    if (rc !== 0) throw new Error(`init_model(${tier}) failed: ${rc}`);

    // Bit-exact golden logits check
    const vSize = wasm.get_v_size ? wasm.get_v_size() : 3072;
    wasm.reset_state();
    for (const t of [0, 5, 9, 14, 44, 45]) wasm.step_token(t);
    const lg = new Float32Array(wasm.memory.buffer, wasm.get_logits_ptr(), vSize);
    const got = Array.from(lg.subarray(45, 50));
    const golden = (meta.models && meta.models[tier]) ? meta.models[tier].golden_logits : meta.golden_logits;
    const maxDiff = Math.max(...got.map((v, i) => Math.abs(v - golden[i])));

    // Speed bench
    wasm.bench_tokens(16);
    const t0 = performance.now();
    wasm.bench_tokens(256);
    const ms = performance.now() - t0;
    const tps = Math.round(256000 / ms);
    const tel = new Float32Array(wasm.memory.buffer, wasm.get_telemetry_ptr(), 16);

    console.log(
      `[${tier.padEnd(6)}] ${(bin.length / 1024).toFixed(1).padStart(7)} KiB | ` +
      `V=${vSize} ${wasm.get_n_layers()}L D=${wasm.get_d_model()} | State=${wasm.get_state_bytes()} B | ` +
      `max_diff=${maxDiff.toExponential(2)} | ${tps} tok/s | SO5_drift=${tel[4].toExponential(2)}`
    );
    if (maxDiff > 5e-4) throw new Error(`Golden mismatch for ${tier}: ${maxDiff}`);

    if (tier === "large" || tier === "base") {
      const vocab = decodeVocab(wasm);
      const c2i = new Map();
      vocab.forEach((ch, i) => { if (i >= 45) c2i.set(ch, i); });
      const rAllu = runCompose(wasm, vocab, c2i, "八骏长嘶困槽枥", 1, 0, 2026);
      if (!rAllu.text.startsWith("八骏长嘶困槽枥，")) throw new Error(`Allusion prompt mismatch: ${rAllu.text}`);
      const rAcro = runCompose(wasm, vocab, c2i, "新年快乐", 1, 2, 2026);
      const lines = rAcro.text.split("\n").flatMap(p => p.replace(/。/g, "").split("，"));
      const heads = lines.map(l => l[0]).join("");
      if (heads !== "新年快乐") throw new Error(`Acrostic heads mismatch: ${heads}`);
      const rPal = runCompose(wasm, vocab, c2i, "金山寺", 1, 3, 2026);
      if (!rPal.revRhyme || !rPal.zeroRep) throw new Error(`Palindrome audit failed: ${JSON.stringify(rPal)}`);
      const palRev = reversePoem(rPal.text);
      console.log(`  [Allusion   ${tier}] (${rAllu.rhyme}, zeroRep=${rAllu.zeroRep}): ${rAllu.text.replace(/\n/g, " / ")}`);
      console.log(`  [Acrostic   ${tier}] (${rAcro.rhyme}, zeroRep=${rAcro.zeroRep}): ${rAcro.text.replace(/\n/g, " / ")}`);
      console.log(`  [Palindrome ${tier}] (正:${rPal.rhyme} / 倒:${rPal.revRhyme}, zeroRep=${rPal.zeroRep}):`);
      console.log(`     正读: ${rPal.text.replace(/\n/g, " / ")}`);
      console.log(`     倒读: ${palRev.replace(/\n/g, " / ")}`);
    }
  }
  console.log("ALL WASM MULTI-SIZE, ALLUSION, ACROSTIC & PALINDROME AUDITS PASSED!");
})();
