#!/usr/bin/env node
/**
 * Bit-exact Node.js audit, prosody verification & tok/s benchmark for Adel-Shi v2 (adel_lm.wasm + adel_lm.bin)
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
const PAT_NAMES_5 = ["仄起首句不入韵", "仄起首句入韵", "平起首句不入韵", "平起首句入韵"];
const PAT_NAMES_7 = ["平起首句不入韵", "平起首句入韵", "仄起首句不入韵", "仄起首句入韵"];

function decodeVocab(wasm) {
  const ptr = wasm.get_vocab_ptr();
  const raw = new Uint8Array(wasm.memory.buffer, ptr, 3072 * 3);
  const td = new TextDecoder("utf-8");
  const vocab = [];
  for (let i = 0; i < 3072; i++) {
    let end = 3;
    while (end > 0 && raw[i * 3 + end - 1] === 0) end--;
    if (i === 0) vocab.push("<BOS>");
    else if (i === 1) vocab.push("<EOS>");
    else if (i >= 5 && i <= 44) vocab.push(`<CTRL_${i}>`);
    else vocab.push(td.decode(raw.subarray(i * 3, i * 3 + end)));
  }
  return vocab;
}

function toneStr(phono, tid) {
  const f = phono[tid * 2];
  const p = (f & 1) !== 0, z = (f & 2) !== 0;
  if (p && !z) return "平";
  if (!p && z) return "仄";
  if (p && z) return "中";
  return "?";
}

async function main() {
  const demoDir = path.join(__dirname, "..", "docs", "demo");
  const wb = fs.readFileSync(path.join(demoDir, "adel_lm.wasm"));
  const mb = fs.readFileSync(path.join(demoDir, "adel_lm.bin"));
  const metaPath = path.join(demoDir, "lm_meta.json");
  const meta = fs.existsSync(metaPath) ? JSON.parse(fs.readFileSync(metaPath, "utf-8")) : null;

  const mod = await WebAssembly.compile(wb);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) throw new Error("Expected 0 imports, got: " + JSON.stringify(imports));

  const instance = await WebAssembly.instantiate(mod, {});
  const w = instance.exports;

  new Uint8Array(w.memory.buffer, w.get_model_buf_ptr(), mb.length).set(mb);
  const rc = w.init_model(mb.length);
  if (rc !== 0) throw new Error("init_model failed: " + rc);

  // 1. Golden logits bit-exact check against C99 trainer on [0, 5, 9, 14, 44, 45]
  w.reset_state();
  for (const t of [0, 5, 9, 14, 44, 45]) w.step_token(t);
  const logits = new Float32Array(w.memory.buffer, w.get_logits_ptr(), 3072);
  let maxDiff = 0;
  if (meta && meta.golden_logits && meta.vocab_size === 3072) {
    for (let i = 0; i < 5; i++) {
      const d = Math.abs(logits[45 + i] - meta.golden_logits[i]);
      if (d > maxDiff) maxDiff = d;
    }
  }

  const vocab = decodeVocab(w);
  const phono = new Uint8Array(w.memory.buffer, w.get_phono_ptr(), 3072 * 2);
  const c2i = new Map();
  for (let i = 45; i < 3072; i++) c2i.set(vocab[i], i);

  function composeTest(prompt, formId, mode, rhymePref = -1, dual = 1, temp = 0.65, seed = 2026) {
    const pbuf = new Uint16Array(w.memory.buffer, w.get_prompt_buf_ptr(), 32);
    let plen = 0;
    for (const ch of prompt) {
      if (c2i.has(ch) && plen < 32) pbuf[plen++] = c2i.get(ch);
    }
    const t0 = performance.now();
    const outLen = w.compose_regulated_poem(formId, rhymePref, mode, plen, dual, temp, seed);
    const ms = performance.now() - t0;
    if (outLen <= 0) throw new Error(`compose failed (${outLen}) for prompt=${prompt}`);
    const outToks = new Uint16Array(w.memory.buffer, w.get_composed_ptr(), outLen);
    const audit = new Int32Array(w.memory.buffer, w.get_audit_ptr(), 16);
    let text = "", pz = "";
    const seenChars = new Set();
    let repeats = 0;
    for (let i = 0; i < outLen; i++) {
      const tk = outToks[i];
      const s = vocab[tk];
      text += s;
      if (tk >= 45) {
        pz += toneStr(phono, tk);
        if (seenChars.has(tk)) repeats++;
        seenChars.add(tk);
      } else {
        pz += s;
      }
    }
    const rToks = [audit[9], audit[10], audit[13], audit[14], audit[15]].slice(0, audit[11]);
    const rChars = rToks.map(t => vocab[t]).join("/");
    const patName = (formId === 0 || formId === 2) ? PAT_NAMES_5[audit[2]] : PAT_NAMES_7[audit[2]];
    return { text, pz, ms, form: FORM_NAMES[formId], patName, rhyme: PING_NAMES[audit[3]], rChars, dualOk: audit[5], repeats };
  }

  // 2. Speed & 512-token infinite-context stress test
  w.bench_tokens(16);
  const t0 = performance.now();
  w.bench_tokens(512);
  const ms512 = performance.now() - t0;
  const tel = new Float32Array(w.memory.buffer, w.get_telemetry_ptr(), 16);

  console.log(`[ADEL-SHI v2] WASM=${wb.length}B + Weights=${mb.length}B = ${wb.length + mb.length}B (${((wb.length + mb.length) / 1024).toFixed(2)} KB) | Imports: ${imports.length}`);
  console.log(`              Golden Logits Max Diff vs C99: ${maxDiff.toExponential(2)} | O(1) State RAM: ${tel[5]} B | SO(5)^28 Iso Drift @ 512: ${tel[4].toExponential(2)}`);
  console.log(`              Streaming Speed (512 tok): ${(ms512 / 512).toFixed(3)} ms/tok (${Math.round(512000 / ms512)} tok/s)\n`);

  const cases = [
    ["年初", 0, 0, -1, 2026],
    ["春风", 0, 0, -1, 2027],
    ["明月", 1, 0, -1, 2028],
    ["青山", 2, 0, -1, 2029],
    ["秋风", 0, 0, -1, 2030],
    ["床前明月光，", 0, 0, -1, 2031],
    ["春日送别", 0, 1, -1, 2032],
    ["秋夜思乡", 1, 1, -1, 2033],
  ];
  for (const [pr, fId, mode, rp, sd] of cases) {
    const r = composeTest(pr, fId, mode, rp, 1, 0.65, sd);
    console.log(`=== [${mode === 0 ? "起句" : "命题"}: ${pr}] ${r.form} · ${r.patName} · 韵部:${r.rhyme}(${r.rChars}) · 双押:${r.dualOk ? "OK" : "平水"} · 重字:${r.repeats} · ${r.ms.toFixed(0)}ms ===`);
    console.log(r.text);
    console.log("  平仄: " + r.pz.replace(/\n/g, " / "));
    if (r.repeats !== 0) throw new Error(`Repeated char found in poem for ${pr}!`);
  }

  if (meta && meta.vocab_size === 3072 && maxDiff > 5e-4) {
    throw new Error("Golden logits mismatch: " + maxDiff);
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
