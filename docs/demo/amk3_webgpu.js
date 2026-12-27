/*
 * Adel-AMK3 WebGPU Compute Engine (100% Pure Adel-DH, 12L D=896 H=14x64 FFN=1536, ~64 MiB)
 * Strictly within WebGPU baseline limits (<= 6 storage buffers/stage, <= 16384 workgroups/dim).
 * Runs all 12 layers + Q8_G32 LM Head in ONE GPU command submission per token!
 * Auto-verifies Golden Logits against manifest; falls back seamlessly to 4-row WASM SIMD128 if unavailable.
 */
window.createWebGPUAMK3 = async function createWebGPUAMK3(modelBytes, manifest) {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return null;

  const device = await adapter.requestDevice();
  const V = 16384, D = 896, NL = 12, NH = 14, HD = 64, FFN = 1536, CK = 4, QGRP = 32;

  function makeBuf(srcU8, usage) {
    const aligned = (srcU8.byteLength + 3) & ~3;
    const buf = device.createBuffer({ size: Math.max(4, aligned), usage: usage | GPUBufferUsage.COPY_DST });
    if (srcU8.byteLength === aligned) {
      device.queue.writeBuffer(buf, 0, srcU8);
    } else {
      const tmp = new Uint8Array(aligned);
      tmp.set(srcU8);
      device.queue.writeBuffer(buf, 0, tmp);
    }
    return buf;
  }

  function makeEmpty(bytes, usage) {
    return device.createBuffer({ size: Math.max(4, (bytes + 3) & ~3), usage });
  }

  // Parse AMK3 binary layout (exact match to mke_compact_v3.py & adel_amk3.c)
  let off = 24;
  const embEl = V * D;
  const eScBytes = (embEl / QGRP) * 2;
  const eQ8Bytes = embEl;
  const eScBuf   = makeBuf(modelBytes.subarray(off, off + eScBytes), GPUBufferUsage.STORAGE); off += eScBytes;
  const eQ8Buf   = makeBuf(modelBytes.subarray(off, off + eQ8Bytes), GPUBufferUsage.STORAGE); off += eQ8Bytes;
  const normFBuf = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;

  const mr = [D, D, D, D, FFN, FFN, D];
  const mc = [D, D, D, D, D, D, FFN];
  // Contiguous DH small block: w_ab_w[28*896] + w_ab_b[28] + h_scale[896]
  const dhPackedFloats = 2 * NH * D + 2 * NH + D;
  const zeroBiasBuf = makeEmpty(Math.max(D, FFN) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const layers = [];

  for (let l = 0; l < NL; l++) {
    const inLnBuf   = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;
    const postLnBuf = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;
    const qBiasBuf  = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;
    const kBiasBuf  = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;
    const vBiasBuf  = makeBuf(modelBytes.subarray(off, off + D * 4), GPUBufferUsage.STORAGE); off += D * 4;
    // Pack conv_q, conv_k, conv_v contiguously (3 * D * CK floats)
    const convWBuf  = makeBuf(modelBytes.subarray(off, off + 3 * D * CK * 4), GPUBufferUsage.STORAGE); off += 3 * D * CK * 4;
    // Pack w_ab_w, w_ab_b, h_scale contiguously
    const dhParBuf  = makeBuf(modelBytes.subarray(off, off + dhPackedFloats * 4), GPUBufferUsage.STORAGE); off += dhPackedFloats * 4;

    const mats = [];
    for (let m = 0; m < 7; m++) {
      const nel = mr[m] * mc[m];
      const scB = (nel / QGRP) * 2;
      const pkB = nel / 2;
      const scBuf = makeBuf(modelBytes.subarray(off, off + scB), GPUBufferUsage.STORAGE); off += scB;
      const pkBuf = makeBuf(modelBytes.subarray(off, off + pkB), GPUBufferUsage.STORAGE); off += pkB;
      mats.push({ scBuf, pkBuf, rows: mr[m], cols: mc[m] });
    }
    const convState = makeEmpty(3 * D * CK * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const sState    = makeEmpty(NH * HD * HD * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    layers.push({ inLnBuf, postLnBuf, qBiasBuf, kBiasBuf, vBiasBuf, convWBuf, dhParBuf, mats, convState, sState });
  }

  // Scratch buffers
  const xBuf       = makeEmpty(D * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const hBuf       = makeEmpty(D * 4, GPUBufferUsage.STORAGE);
  const rawQkvBuf  = makeEmpty(3 * D * 4, GPUBufferUsage.STORAGE);
  const qkvBuf     = makeEmpty(3 * D * 4, GPUBufferUsage.STORAGE);
  const yDhBuf     = makeEmpty(D * 4, GPUBufferUsage.STORAGE);
  const yOBuf      = makeEmpty(D * 4, GPUBufferUsage.STORAGE);
  const ffGBuf     = makeEmpty(FFN * 4, GPUBufferUsage.STORAGE);
  const ffUBuf     = makeEmpty(FFN * 4, GPUBufferUsage.STORAGE);
  const logitsBuf  = makeEmpty(V * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
  const readBuf    = makeEmpty(V * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const tokUni     = makeEmpty(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

  function makeDimsUni(rows, cols, outOff) {
    return makeBuf(new Uint8Array(new Uint32Array([rows, cols, cols >> 5, outOff || 0]).buffer), GPUBufferUsage.UNIFORM);
  }
  const uniQ    = makeDimsUni(D, D, 0);
  const uniK    = makeDimsUni(D, D, D);
  const uniV    = makeDimsUni(D, D, 2 * D);
  const uniOut  = makeDimsUni(D, D, 0);
  const uniFfnU = makeDimsUni(FFN, D, 0);
  const uniFfnD = makeDimsUni(D, FFN, 0);
  const uniLm   = makeDimsUni(V, D, 0);

  const wgsl = /* wgsl */`
    struct Dims { rows: u32, cols: u32, ngrp: u32, out_off: u32 };
    struct TokInfo { tok: u32, p1: u32, p2: u32, p3: u32 };

    // 1. Embed Q8_G32 lookup (D=896 -> 4 wg x 256)
    @group(0) @binding(0) var<uniform> tok_u: TokInfo;
    @group(0) @binding(1) var<storage, read> e_sc: array<u32>;
    @group(0) @binding(2) var<storage, read> e_q8: array<u32>;
    @group(0) @binding(3) var<storage, read_write> e_out: array<f32>;

    @compute @workgroup_size(256)
    fn embed_q8(@builtin(global_invocation_id) gid: vec3<u32>) {
      let i = gid.x;
      if (i >= 896u) { return; }
      let g = tok_u.tok * 28u + (i >> 5u);
      let sp = unpack2x16float(e_sc[g >> 1u]);
      let s = select(sp.x, sp.y, (g & 1u) != 0u);
      let byte_idx = tok_u.tok * 896u + i;
      let word = e_q8[byte_idx >> 2u];
      let shift = (byte_idx & 3u) * 8u;
      let q = extractBits(i32(word), shift, 8u);
      e_out[i] = f32(q) * s;
    }

    // 2. RMSNorm (D=896, 1 wg of 256 threads)
    @group(0) @binding(0) var<storage, read> rn_x: array<f32>;
    @group(0) @binding(1) var<storage, read> rn_w: array<f32>;
    @group(0) @binding(2) var<storage, read_write> rn_y: array<f32>;
    var<workgroup> rn_sh: array<f32, 256>;

    @compute @workgroup_size(256)
    fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
      let t = lid.x;
      var s: f32 = 0.0;
      for (var i = t; i < 896u; i += 256u) {
        let v = rn_x[i];
        s += v * v;
      }
      rn_sh[t] = s;
      workgroupBarrier();
      for (var st = 128u; st > 0u; st >>= 1u) {
        if (t < st) { rn_sh[t] += rn_sh[t + st]; }
        workgroupBarrier();
      }
      let inv = inverseSqrt(rn_sh[0] / 896.0 + 1e-6);
      for (var i = t; i < 896u; i += 256u) {
        rn_y[i] = rn_x[i] * inv * rn_w[i];
      }
    }

    // 3. Q4_G32 MatVec + Bias (1 wg of 32 threads per row, <= 5 storage buffers!)
    @group(0) @binding(0) var<uniform> mv_d: Dims;
    @group(0) @binding(1) var<storage, read> mv_sc: array<u32>;
    @group(0) @binding(2) var<storage, read> mv_pk: array<u32>;
    @group(0) @binding(3) var<storage, read> mv_x: array<f32>;
    @group(0) @binding(4) var<storage, read> mv_b: array<f32>;
    @group(0) @binding(5) var<storage, read_write> mv_y: array<f32>;
    var<workgroup> mv_sh: array<f32, 32>;

    @compute @workgroup_size(32)
    fn matvec_q4(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
      let r = wid.x;
      if (r >= mv_d.rows) { return; }
      let t = lid.x;
      let ngrp = mv_d.ngrp;
      let sc_base = r * ngrp;
      let pk_base = r * (mv_d.cols >> 3u);
      var acc: f32 = 0.0;
      for (var g = t; g < ngrp; g += 32u) {
        let sg = sc_base + g;
        let sp = unpack2x16float(mv_sc[sg >> 1u]);
        let scale = select(sp.x, sp.y, (sg & 1u) != 0u);
        let p0 = pk_base + g * 4u;
        let x0 = g * 32u;
        var gs: f32 = 0.0;
        for (var w = 0u; w < 4u; w++) {
          let word = mv_pk[p0 + w];
          let xb = x0 + w * 8u;
          gs += f32(i32((word >>  0u) & 0xFu) - 8) * mv_x[xb + 0u];
          gs += f32(i32((word >>  4u) & 0xFu) - 8) * mv_x[xb + 1u];
          gs += f32(i32((word >>  8u) & 0xFu) - 8) * mv_x[xb + 2u];
          gs += f32(i32((word >> 12u) & 0xFu) - 8) * mv_x[xb + 3u];
          gs += f32(i32((word >> 16u) & 0xFu) - 8) * mv_x[xb + 4u];
          gs += f32(i32((word >> 20u) & 0xFu) - 8) * mv_x[xb + 5u];
          gs += f32(i32((word >> 24u) & 0xFu) - 8) * mv_x[xb + 6u];
          gs += f32(i32((word >> 28u) & 0xFu) - 8) * mv_x[xb + 7u];
        }
        acc += gs * scale;
      }
      mv_sh[t] = acc;
      workgroupBarrier();
      if (t < 16u) { mv_sh[t] += mv_sh[t + 16u]; } workgroupBarrier();
      if (t <  8u) { mv_sh[t] += mv_sh[t +  8u]; } workgroupBarrier();
      if (t <  4u) { mv_sh[t] += mv_sh[t +  4u]; } workgroupBarrier();
      if (t <  2u) { mv_sh[t] += mv_sh[t +  2u]; } workgroupBarrier();
      if (t == 0u) { mv_y[mv_d.out_off + r] = mv_sh[0] + mv_sh[1] + mv_b[r]; }
    }

    // 4. Q8_G32 MatVec for LM Head (16384 x 896, ngrp=28, 32 threads per row)
    @compute @workgroup_size(32)
    fn matvec_q8(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
      let r = wid.x;
      if (r >= mv_d.rows) { return; }
      let t = lid.x;
      var acc: f32 = 0.0;
      if (t < 28u) {
        let sg = r * 28u + t;
        let sp = unpack2x16float(mv_sc[sg >> 1u]);
        let scale = select(sp.x, sp.y, (sg & 1u) != 0u);
        let p0 = r * 224u + t * 8u;
        let x0 = t * 32u;
        var gs: f32 = 0.0;
        for (var w = 0u; w < 8u; w++) {
          let word = i32(mv_pk[p0 + w]);
          let xb = x0 + w * 4u;
          gs += f32(extractBits(word,  0u, 8u)) * mv_x[xb + 0u];
          gs += f32(extractBits(word,  8u, 8u)) * mv_x[xb + 1u];
          gs += f32(extractBits(word, 16u, 8u)) * mv_x[xb + 2u];
          gs += f32(extractBits(word, 24u, 8u)) * mv_x[xb + 3u];
        }
        acc = gs * scale;
      }
      mv_sh[t] = acc;
      workgroupBarrier();
      if (t < 16u) { mv_sh[t] += mv_sh[t + 16u]; } workgroupBarrier();
      if (t <  8u) { mv_sh[t] += mv_sh[t +  8u]; } workgroupBarrier();
      if (t <  4u) { mv_sh[t] += mv_sh[t +  4u]; } workgroupBarrier();
      if (t <  2u) { mv_sh[t] += mv_sh[t +  2u]; } workgroupBarrier();
      if (t == 0u) { mv_y[r] = mv_sh[0] + mv_sh[1]; }
    }

    // 5. Causal Depthwise Conv1D (K=4, linear) over 3*896 = 2688 channels
    @group(0) @binding(0) var<storage, read> cv_in: array<f32>;
    @group(0) @binding(1) var<storage, read> cv_w: array<f32>;
    @group(0) @binding(2) var<storage, read_write> cv_st: array<f32>;
    @group(0) @binding(3) var<storage, read_write> cv_out: array<f32>;

    @compute @workgroup_size(64)
    fn conv_lin(@builtin(global_invocation_id) gid: vec3<u32>) {
      let c = gid.x;
      if (c >= 2688u) { return; }
      let b = c * 4u;
      let s0 = cv_st[b + 1u];
      let s1 = cv_st[b + 2u];
      let s2 = cv_st[b + 3u];
      let s3 = cv_in[c];
      cv_st[b + 0u] = s0; cv_st[b + 1u] = s1; cv_st[b + 2u] = s2; cv_st[b + 3u] = s3;
      cv_out[c] = cv_w[b + 0u]*s0 + cv_w[b + 1u]*s1 + cv_w[b + 2u]*s2 + cv_w[b + 3u]*s3;
    }

    // 6. Pure Adel-DH Matrix-State Householder + Multi-Scale Wold Update (14 wg x 64 threads!)
    // dh_p layout: w_ab_w[0..25087] (28*896), w_ab_b[25088..25115] (28), h_scale[25116..26011] (896)
    @group(0) @binding(0) var<storage, read> dh_h: array<f32>;
    @group(0) @binding(1) var<storage, read> dh_qkv: array<f32>;
    @group(0) @binding(2) var<storage, read> dh_p: array<f32>;
    @group(0) @binding(3) var<storage, read_write> dh_S: array<f32>;
    @group(0) @binding(4) var<storage, read_write> dh_y: array<f32>;

    var<workgroup> sh_q: array<f32, 64>;
    var<workgroup> sh_k: array<f32, 64>;
    var<workgroup> sh_r1: array<f32, 64>;
    var<workgroup> sh_r2: array<f32, 64>;

    @compute @workgroup_size(64)
    fn dh_step(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
      let hh = wid.x;
      let i = lid.x;
      let h_off = hh * 64u;

      var da: f32 = 0.0;
      var db: f32 = 0.0;
      let pa_base = hh * 896u;
      let pb_base = (14u + hh) * 896u;
      for (var d = i; d < 896u; d += 64u) {
        let hv = dh_h[d];
        da += dh_p[pa_base + d] * hv;
        db += dh_p[pb_base + d] * hv;
      }
      sh_r1[i] = da;
      sh_r2[i] = db;
      workgroupBarrier();
      for (var st = 32u; st > 0u; st >>= 1u) {
        if (i < st) { sh_r1[i] += sh_r1[i + st]; sh_r2[i] += sh_r2[i + st]; }
        workgroupBarrier();
      }
      let a_z = sh_r1[0] + dh_p[25088u + hh];
      let b_z = sh_r2[0] + dh_p[25088u + 14u + hh];
      let a_min  = select(select(0.97, 0.90, hh < 8u), 0.0, hh < 4u);
      let a_span = select(select(0.0299, 0.099, hh < 8u), 0.995, hh < 4u);
      let alpha = a_min + a_span / (1.0 + exp(-a_z));
      let beta  = 2.0 / (1.0 + exp(-b_z));

      let q_raw = dh_qkv[h_off + i];
      let k_raw = dh_qkv[896u + h_off + i];
      let v_val = dh_qkv[1792u + h_off + i];
      sh_r1[i] = q_raw * q_raw;
      sh_r2[i] = k_raw * k_raw;
      workgroupBarrier();
      for (var st = 32u; st > 0u; st >>= 1u) {
        if (i < st) { sh_r1[i] += sh_r1[i + st]; sh_r2[i] += sh_r2[i + st]; }
        workgroupBarrier();
      }
      sh_q[i] = q_raw / (sqrt(sh_r1[0]) + 1e-6);
      sh_k[i] = k_raw / (sqrt(sh_r2[0]) + 1e-6);
      workgroupBarrier();

      let row_base = hh * 4096u + i * 64u;
      var sk: f32 = 0.0;
      for (var j = 0u; j < 64u; j++) {
        let sv = dh_S[row_base + j] * alpha;
        dh_S[row_base + j] = sv;
        sk += sv * sh_k[j];
      }
      let dl = beta * (v_val - sk);
      var yi: f32 = 0.0;
      for (var j = 0u; j < 64u; j++) {
        let nv = dh_S[row_base + j] + dl * sh_k[j];
        dh_S[row_base + j] = nv;
        yi += nv * sh_q[j];
      }
      dh_y[h_off + i] = yi * dh_p[25116u + h_off + i];
    }

    // 7. SwiGLU (FFN=1536) & Residual Add (D=896)
    @group(0) @binding(0) var<storage, read_write> sg_g: array<f32>;
    @group(0) @binding(1) var<storage, read> sg_u: array<f32>;
    @compute @workgroup_size(64)
    fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
      let i = gid.x;
      if (i >= 1536u) { return; }
      let g = sg_g[i];
      sg_g[i] = (g / (1.0 + exp(-g))) * sg_u[i];
    }

    @group(0) @binding(0) var<storage, read_write> va_x: array<f32>;
    @group(0) @binding(1) var<storage, read> va_d: array<f32>;
    @compute @workgroup_size(256)
    fn vec_add(@builtin(global_invocation_id) gid: vec3<u32>) {
      let i = gid.x;
      if (i >= 896u) { return; }
      va_x[i] += va_d[i];
    }
  `;

  const mod = device.createShaderModule({ code: wgsl });
  const pEmbed = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "embed_q8" } });
  const pRms   = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "rmsnorm" } });
  const pMvQ4  = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "matvec_q4" } });
  const pMvQ8  = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "matvec_q8" } });
  const pConv  = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "conv_lin" } });
  const pDh    = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "dh_step" } });
  const pSwi   = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "swiglu" } });
  const pAdd   = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "vec_add" } });

  function bg(pipe, bufs) {
    return device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: bufs.map((b, idx) => ({ binding: idx, resource: { buffer: b } }))
    });
  }

  const bgEmbed = bg(pEmbed, [tokUni, eScBuf, eQ8Buf, xBuf]);
  const bgRmsF  = bg(pRms, [xBuf, normFBuf, hBuf]);
  const bgLm    = device.createBindGroup({
    layout: pMvQ8.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniLm } },
      { binding: 1, resource: { buffer: eScBuf } },
      { binding: 2, resource: { buffer: eQ8Buf } },
      { binding: 3, resource: { buffer: hBuf } },
      { binding: 5, resource: { buffer: logitsBuf } }
    ]
  });
  const bgSwi   = bg(pSwi, [ffGBuf, ffUBuf]);
  const bgAdd   = bg(pAdd, [xBuf, yOBuf]);

  const layerBGs = layers.map(L => ({
    rmsIn:   bg(pRms, [xBuf, L.inLnBuf, hBuf]),
    qP:      bg(pMvQ4, [uniQ, L.mats[0].scBuf, L.mats[0].pkBuf, hBuf, L.qBiasBuf, rawQkvBuf]),
    kP:      bg(pMvQ4, [uniK, L.mats[1].scBuf, L.mats[1].pkBuf, hBuf, L.kBiasBuf, rawQkvBuf]),
    vP:      bg(pMvQ4, [uniV, L.mats[2].scBuf, L.mats[2].pkBuf, hBuf, L.vBiasBuf, rawQkvBuf]),
    conv:    bg(pConv, [rawQkvBuf, L.convWBuf, L.convState, qkvBuf]),
    dh:      bg(pDh, [hBuf, qkvBuf, L.dhParBuf, L.sState, yDhBuf]),
    outP:    bg(pMvQ4, [uniOut, L.mats[3].scBuf, L.mats[3].pkBuf, yDhBuf, zeroBiasBuf, yOBuf]),
    rmsPost: bg(pRms, [xBuf, L.postLnBuf, hBuf]),
    gate:    bg(pMvQ4, [uniFfnU, L.mats[4].scBuf, L.mats[4].pkBuf, hBuf, zeroBiasBuf, ffGBuf]),
    up:      bg(pMvQ4, [uniFfnU, L.mats[5].scBuf, L.mats[5].pkBuf, hBuf, zeroBiasBuf, ffUBuf]),
    down:    bg(pMvQ4, [uniFfnD, L.mats[6].scBuf, L.mats[6].pkBuf, ffGBuf, zeroBiasBuf, yOBuf]),
  }));

  function resetState() {
    const enc = device.createCommandEncoder();
    for (let l = 0; l < NL; l++) {
      enc.clearBuffer(layers[l].convState);
      enc.clearBuffer(layers[l].sState);
    }
    device.queue.submit([enc.finish()]);
  }

  async function stepToken(tok, computeLogits, targetLogitsF32) {
    device.queue.writeBuffer(tokUni, 0, new Uint32Array([tok >>> 0, 0, 0, 0]));
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();

    pass.setPipeline(pEmbed); pass.setBindGroup(0, bgEmbed); pass.dispatchWorkgroups(4);
    for (let l = 0; l < NL; l++) {
      const b = layerBGs[l];
      pass.setPipeline(pRms);  pass.setBindGroup(0, b.rmsIn);   pass.dispatchWorkgroups(1);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.qP);      pass.dispatchWorkgroups(D);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.kP);      pass.dispatchWorkgroups(D);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.vP);      pass.dispatchWorkgroups(D);
      pass.setPipeline(pConv); pass.setBindGroup(0, b.conv);    pass.dispatchWorkgroups(42);
      pass.setPipeline(pDh);   pass.setBindGroup(0, b.dh);      pass.dispatchWorkgroups(NH);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.outP);    pass.dispatchWorkgroups(D);
      pass.setPipeline(pAdd);  pass.setBindGroup(0, bgAdd);     pass.dispatchWorkgroups(4);
      pass.setPipeline(pRms);  pass.setBindGroup(0, b.rmsPost); pass.dispatchWorkgroups(1);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.gate);    pass.dispatchWorkgroups(FFN);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.up);      pass.dispatchWorkgroups(FFN);
      pass.setPipeline(pSwi);  pass.setBindGroup(0, bgSwi);     pass.dispatchWorkgroups(FFN / 64);
      pass.setPipeline(pMvQ4); pass.setBindGroup(0, b.down);    pass.dispatchWorkgroups(D);
      pass.setPipeline(pAdd);  pass.setBindGroup(0, bgAdd);     pass.dispatchWorkgroups(4);
    }
    if (computeLogits) {
      pass.setPipeline(pRms);  pass.setBindGroup(0, bgRmsF); pass.dispatchWorkgroups(1);
      pass.setPipeline(pMvQ8); pass.setBindGroup(0, bgLm);   pass.dispatchWorkgroups(V);
    }
    pass.end();
    if (computeLogits) {
      enc.copyBufferToBuffer(logitsBuf, 0, readBuf, 0, V * 4);
    }
    device.queue.submit([enc.finish()]);
    if (computeLogits) {
      await readBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Float32Array(readBuf.getMappedRange());
      targetLogitsF32.set(mapped);
      readBuf.unmap();
    }
  }

  // Self-verify Golden Logits against manifest.golden_prompt!
  resetState();
  const tmpLogits = new Float32Array(V);
  for (let i = 0; i < manifest.golden_prompt.length; i++) {
    await stepToken(manifest.golden_prompt[i], i === manifest.golden_prompt.length - 1, tmpLogits);
  }
  let maxDiff = 0;
  for (let i = 0; i < manifest.golden_logits.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(tmpLogits[i] - manifest.golden_logits[i]));
  }
  if (!Number.isFinite(maxDiff) || maxDiff > 0.05) {
    console.warn("WebGPU AMK3 golden parity mismatch:", maxDiff, Array.from(tmpLogits.slice(0, 5)));
    return null;
  }
  resetState();
  return {
    name: "WebGPU",
    goldenDiff: maxDiff,
    resetState,
    stepToken
  };
};
