/*
 * Adel-AMQ3 — Freestanding C99 -> wasm32 SIMD128 Engine (ZERO libc, ZERO JS imports!)
 * 100% Pure Adel-DH (24L Uniform GDN/Householder-Delta, 0 Attention, 0 KV-Cache!)
 * Extracted via MKE from Qwen3.5-0.8B (18 Native GDN + 6 Attention->Adel-DH Pullback):
 *   - V = 16,384 (Q8_G32 tied embed/lm_head), D = 1024, NL = 24, NH = 16, HD = 128, FFN = 3584, CONV_K = 4
 *   - Strictly O(L) linear time & O(1) constant state: 24 * (16*128*128 + 6144*4) * 4 = 27,525,120 B (26.25 MiB)
 *   - 4-Row Register-Tiled WASM SIMD128 Q4_G32 + Q8_G32 matvec!
 */
#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define V_SIZE    16384
#define D_MODEL   1024
#define N_LAYERS  24
#define N_HEADS   16
#define HEAD_DIM  128
#define QKV_DIM   6144
#define Z_DIM     2048
#define FFN_DIM   3584
#define CONV_K    4
#define Q_GRP     32

typedef float    u_f32 __attribute__((aligned(1)));
typedef uint16_t u_u16 __attribute__((aligned(1)));

/* 368 MiB static model buffer (zero malloc, zero libc!) */
static uint8_t model_buf[368 * 1024 * 1024];
static int32_t model_ready = 0;

/* Zero-copy Q8_G32 embed/lm_head pointers */
static const u_u16  *E_sc = 0;
static const int8_t *E_q8 = 0;
static const u_f32  *norm_f_ptr = 0;

typedef struct {
    const u_f32 *in_ln;      /* [1024] */
    const u_f32 *post_ln;    /* [1024] */
    const u_f32 *conv_w;     /* [6144 * 4] */
    const u_f32 *a_exp;      /* [16] */
    const u_f32 *dt_b;       /* [16] */
    const u_f32 *gnorm_w;    /* [128] */
    const u_f32 *proj_a_w;   /* [16 * 1024] */
    const u_f32 *proj_b_w;   /* [16 * 1024] */
    float        beta_scale;
    /* 0=in_proj_qkv[6144,1024], 1=in_proj_z[2048,1024], 2=out_proj[1024,2048],
       3=gate_proj[3584,1024],   4=up_proj[3584,1024],   5=down_proj[1024,3584] */
    const u_u16   *sc[6];
    const uint8_t *pk[6];
} LayerPtrs;

static LayerPtrs L[N_LAYERS];

/* Strictly O(1) Constant Recurrent State: 24 * (16*128*128 + 6144*4) * 4 = 27,525,120 B */
static float conv_buf[N_LAYERS][QKV_DIM][CONV_K];
static float S_state[N_LAYERS][N_HEADS][HEAD_DIM][HEAD_DIM];
static int32_t step_count = 0;

/* Sampling & Telemetry Buffers */
static float    logits_buf[V_SIZE];
static int32_t  top5_ids[5];
static float    top5_probs[5];
static float    telemetry[16];
static int32_t  recent_toks[128];
static int32_t  recent_len = 0;
static uint32_t prng_s = 2026122719u;

/* Fast LUT for IEEE-754 FP16 -> FP32 */
static float fp16_lut[65536];
static int32_t lut_ready = 0;

static void init_fp16_lut(void) {
    if (lut_ready) return;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t out;
        if (exp == 0u) {
            if (mant == 0u) out = sign;
            else {
                exp = 127u - 14u;
                while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                out = sign | (exp << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            out = sign | 0x7F800000u | (mant << 13);
        } else {
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
        union { uint32_t u; float f; } v;
        v.u = out;
        fp16_lut[h] = v.f;
    }
    lut_ready = 1;
}

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    const float ln2 = 0.69314718056f;
    const float inv_ln2 = 1.44269504089f;
    float kf = x * inv_ln2;
    int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = x - (float)k * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { uint32_t u; float f; } sc;
    int32_t e = k + 127;
    if (e <= 0) return 0.0f;
    if (e >= 255) return 1e30f;
    sc.u = (uint32_t)e << 23;
    return p * sc.f;
}

static inline float fast_log2f(float x) {
    if (x <= 1e-30f) return -100.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f - 1.0f;
    float t = m / (m + 2.0f);
    float t2 = t * t;
    float lnm = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)));
    return (float)e + lnm * 1.44269504089f;
}

static inline float fast_logf(float x) {
    return fast_log2f(x) * 0.69314718056f;
}

static inline float fast_softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return fast_expf(x);
    return fast_logf(1.0f + fast_expf(x));
}

static inline float fast_sigmoidf(float x) {
    if (x >= 0.0f) { float z = fast_expf(-x); return 1.0f / (1.0f + z); }
    else           { float z = fast_expf(x);  return z / (1.0f + z); }
}

static inline float fast_siluf(float x) { return x * fast_sigmoidf(x); }

static inline float hsum4(v128_t v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}

static void rmsnorm_f32(const float *x, const u_f32 *w, float *out, int n) {
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int i = 0; i < n; i += 4) {
        v128_t xv = wasm_v128_load(x + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(xv, xv));
    }
    float inv = 1.0f / __builtin_sqrtf(hsum4(acc) / (float)n + 1e-6f);
    v128_t vinv = wasm_f32x4_splat(inv);
    for (int i = 0; i < n; i += 4) {
        v128_t xv = wasm_v128_load(x + i);
        v128_t wv = wasm_v128_load(w + i);
        wasm_v128_store(out + i, wasm_f32x4_mul(wasm_f32x4_mul(xv, vinv), wv));
    }
}

/* Helper: dot product of one Q4_G32 group (32 weights) with 8 preloaded f32x4 x vectors */
static inline v128_t q4_grp_dot(const uint8_t *rp, float scale,
                                v128_t x0, v128_t x1, v128_t x2, v128_t x3,
                                v128_t x4, v128_t x5, v128_t x6, v128_t x7,
                                v128_t vmask, v128_t voff) {
    v128_t raw = wasm_v128_load(rp);
    v128_t qlo = wasm_i8x16_sub(wasm_v128_and(raw, vmask), voff);
    v128_t qhi = wasm_i8x16_sub(wasm_u8x16_shr(raw, 4), voff);
    v128_t q0_15  = wasm_i8x16_shuffle(qlo, qhi, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23);
    v128_t q16_31 = wasm_i8x16_shuffle(qlo, qhi, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31);
    v128_t s0 = wasm_i16x8_extend_low_i8x16(q0_15);
    v128_t s1 = wasm_i16x8_extend_high_i8x16(q0_15);
    v128_t s2 = wasm_i16x8_extend_low_i8x16(q16_31);
    v128_t s3 = wasm_i16x8_extend_high_i8x16(q16_31);
    v128_t gs = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s0)),  x0);
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s0)), x1));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s1)),  x2));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s1)), x3));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s2)),  x4));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s2)), x5));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s3)),  x6));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s3)), x7));
    return wasm_f32x4_mul(gs, wasm_f32x4_splat(scale));
}

/* 4-Row Register-Tiled WASM SIMD128 Q4_G32 Matrix-Vector Multiply */
static void matvec_q4_simd4(const u_u16 *sc, const uint8_t *pk, const float *x, float *y, int rows, int cols) {
    const int ngrp = cols >> 5;
    const size_t row_pk_stride = (size_t)(cols >> 1);
    const v128_t vmask = wasm_i8x16_splat(0x0F);
    const v128_t voff  = wasm_i8x16_splat(8);

    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const u_u16 *sc0 = sc + (size_t)(r + 0) * ngrp;
        const u_u16 *sc1 = sc + (size_t)(r + 1) * ngrp;
        const u_u16 *sc2 = sc + (size_t)(r + 2) * ngrp;
        const u_u16 *sc3 = sc + (size_t)(r + 3) * ngrp;
        const uint8_t *pk0 = pk + (size_t)(r + 0) * row_pk_stride;
        const uint8_t *pk1 = pk + (size_t)(r + 1) * row_pk_stride;
        const uint8_t *pk2 = pk + (size_t)(r + 2) * row_pk_stride;
        const uint8_t *pk3 = pk + (size_t)(r + 3) * row_pk_stride;

        v128_t a0 = wasm_f32x4_splat(0.0f);
        v128_t a1 = wasm_f32x4_splat(0.0f);
        v128_t a2 = wasm_f32x4_splat(0.0f);
        v128_t a3 = wasm_f32x4_splat(0.0f);

        for (int g = 0; g < ngrp; g++) {
            const float *gx = x + (g << 5);
            v128_t x0 = wasm_v128_load(gx + 0);
            v128_t x1 = wasm_v128_load(gx + 4);
            v128_t x2 = wasm_v128_load(gx + 8);
            v128_t x3 = wasm_v128_load(gx + 12);
            v128_t x4 = wasm_v128_load(gx + 16);
            v128_t x5 = wasm_v128_load(gx + 20);
            v128_t x6 = wasm_v128_load(gx + 24);
            v128_t x7 = wasm_v128_load(gx + 28);
            size_t poff = (size_t)(g << 4);
            a0 = wasm_f32x4_add(a0, q4_grp_dot(pk0 + poff, fp16_lut[sc0[g]], x0,x1,x2,x3,x4,x5,x6,x7, vmask, voff));
            a1 = wasm_f32x4_add(a1, q4_grp_dot(pk1 + poff, fp16_lut[sc1[g]], x0,x1,x2,x3,x4,x5,x6,x7, vmask, voff));
            a2 = wasm_f32x4_add(a2, q4_grp_dot(pk2 + poff, fp16_lut[sc2[g]], x0,x1,x2,x3,x4,x5,x6,x7, vmask, voff));
            a3 = wasm_f32x4_add(a3, q4_grp_dot(pk3 + poff, fp16_lut[sc3[g]], x0,x1,x2,x3,x4,x5,x6,x7, vmask, voff));
        }
        y[r + 0] = hsum4(a0);
        y[r + 1] = hsum4(a1);
        y[r + 2] = hsum4(a2);
        y[r + 3] = hsum4(a3);
    }
    for (; r < rows; r++) {
        const u_u16 *sc0 = sc + (size_t)r * ngrp;
        const uint8_t *pk0 = pk + (size_t)r * row_pk_stride;
        v128_t a0 = wasm_f32x4_splat(0.0f);
        for (int g = 0; g < ngrp; g++) {
            const float *gx = x + (g << 5);
            a0 = wasm_f32x4_add(a0, q4_grp_dot(pk0 + (g << 4), fp16_lut[sc0[g]],
                wasm_v128_load(gx + 0), wasm_v128_load(gx + 4), wasm_v128_load(gx + 8), wasm_v128_load(gx + 12),
                wasm_v128_load(gx + 16), wasm_v128_load(gx + 20), wasm_v128_load(gx + 24), wasm_v128_load(gx + 28),
                vmask, voff));
        }
        y[r] = hsum4(a0);
    }
}

/* Helper: dot product of one Q8_G32 group (32 signed int8 weights) */
static inline v128_t q8_grp_dot(const int8_t *rp, float scale,
                                v128_t x0, v128_t x1, v128_t x2, v128_t x3,
                                v128_t x4, v128_t x5, v128_t x6, v128_t x7) {
    v128_t q0_15  = wasm_v128_load(rp);
    v128_t q16_31 = wasm_v128_load(rp + 16);
    v128_t s0 = wasm_i16x8_extend_low_i8x16(q0_15);
    v128_t s1 = wasm_i16x8_extend_high_i8x16(q0_15);
    v128_t s2 = wasm_i16x8_extend_low_i8x16(q16_31);
    v128_t s3 = wasm_i16x8_extend_high_i8x16(q16_31);
    v128_t gs = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s0)),  x0);
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s0)), x1));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s1)),  x2));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s1)), x3));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s2)),  x4));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s2)), x5));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(s3)),  x6));
    gs = wasm_f32x4_add(gs, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(s3)), x7));
    return wasm_f32x4_mul(gs, wasm_f32x4_splat(scale));
}

/* 4-Row Register-Tiled WASM SIMD128 Q8_G32 Matrix-Vector Multiply (for LM Head!) */
static void matvec_q8_simd4(const u_u16 *sc, const int8_t *q8, const float *x, float *y, int rows, int cols) {
    const int ngrp = cols >> 5;
    for (int r = 0; r < rows; r += 4) {
        const u_u16 *sc0 = sc + (size_t)(r + 0) * ngrp;
        const u_u16 *sc1 = sc + (size_t)(r + 1) * ngrp;
        const u_u16 *sc2 = sc + (size_t)(r + 2) * ngrp;
        const u_u16 *sc3 = sc + (size_t)(r + 3) * ngrp;
        const int8_t *p0 = q8 + (size_t)(r + 0) * cols;
        const int8_t *p1 = q8 + (size_t)(r + 1) * cols;
        const int8_t *p2 = q8 + (size_t)(r + 2) * cols;
        const int8_t *p3 = q8 + (size_t)(r + 3) * cols;

        v128_t a0 = wasm_f32x4_splat(0.0f);
        v128_t a1 = wasm_f32x4_splat(0.0f);
        v128_t a2 = wasm_f32x4_splat(0.0f);
        v128_t a3 = wasm_f32x4_splat(0.0f);

        for (int g = 0; g < ngrp; g++) {
            const float *gx = x + (g << 5);
            v128_t x0 = wasm_v128_load(gx + 0);
            v128_t x1 = wasm_v128_load(gx + 4);
            v128_t x2 = wasm_v128_load(gx + 8);
            v128_t x3 = wasm_v128_load(gx + 12);
            v128_t x4 = wasm_v128_load(gx + 16);
            v128_t x5 = wasm_v128_load(gx + 20);
            v128_t x6 = wasm_v128_load(gx + 24);
            v128_t x7 = wasm_v128_load(gx + 28);
            size_t poff = (size_t)(g << 5);
            a0 = wasm_f32x4_add(a0, q8_grp_dot(p0 + poff, fp16_lut[sc0[g]], x0,x1,x2,x3,x4,x5,x6,x7));
            a1 = wasm_f32x4_add(a1, q8_grp_dot(p1 + poff, fp16_lut[sc1[g]], x0,x1,x2,x3,x4,x5,x6,x7));
            a2 = wasm_f32x4_add(a2, q8_grp_dot(p2 + poff, fp16_lut[sc2[g]], x0,x1,x2,x3,x4,x5,x6,x7));
            a3 = wasm_f32x4_add(a3, q8_grp_dot(p3 + poff, fp16_lut[sc3[g]], x0,x1,x2,x3,x4,x5,x6,x7));
        }
        y[r + 0] = hsum4(a0);
        y[r + 1] = hsum4(a1);
        y[r + 2] = hsum4(a2);
        y[r + 3] = hsum4(a3);
    }
}

static void load_emb_q8(int32_t tok, float *out) {
    const int ngrp = D_MODEL >> 5;
    const u_u16  *rsc = E_sc + (size_t)tok * ngrp;
    const int8_t *rq8 = E_q8 + (size_t)tok * D_MODEL;
    for (int g = 0; g < ngrp; g++) {
        float s = fp16_lut[rsc[g]];
        const int8_t *gp = rq8 + (g << 5);
        float *go = out + (g << 5);
        for (int k = 0; k < 32; k++) go[k] = (float)gp[k] * s;
    }
}

WASM_EXPORT uint8_t *get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float   *get_logits_ptr(void)    { return logits_buf; }
WASM_EXPORT int32_t *get_top5_ids_ptr(void)  { return top5_ids; }
WASM_EXPORT float   *get_top5_probs_ptr(void){ return top5_probs; }
WASM_EXPORT float   *get_telemetry_ptr(void) { return telemetry; }

WASM_EXPORT void reset_state(void) {
    for (int l = 0; l < N_LAYERS; l++) {
        for (int c = 0; c < QKV_DIM; c++)
            for (int k = 0; k < CONV_K; k++)
                conv_buf[l][c][k] = 0.0f;
        for (int h = 0; h < N_HEADS; h++)
            for (int i = 0; i < HEAD_DIM; i++)
                for (int j = 0; j < HEAD_DIM; j++)
                    S_state[l][h][i][j] = 0.0f;
    }
    step_count = 0;
    recent_len = 0;
    for (int i = 0; i < 16; i++) telemetry[i] = 0.0f;
    telemetry[5] = (float)(N_LAYERS * (N_HEADS * HEAD_DIM * HEAD_DIM * 4 + QKV_DIM * CONV_K * 4));
}

WASM_EXPORT int32_t init_model(int32_t byte_len) {
    init_fp16_lut();
    if (byte_len < 64 || (size_t)byte_len > sizeof(model_buf)) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'M' || model_buf[2] != 'Q' || model_buf[3] != '3') return -2;

    uint16_t v   = rd_u16(model_buf + 4);
    uint16_t d   = rd_u16(model_buf + 6);
    uint16_t nl  = rd_u16(model_buf + 8);
    uint16_t nh  = rd_u16(model_buf + 10);
    uint16_t hd  = rd_u16(model_buf + 12);
    uint16_t ffn = rd_u16(model_buf + 14);
    uint16_t ck  = rd_u16(model_buf + 16);
    if (v != V_SIZE || d != D_MODEL || nl != N_LAYERS || nh != N_HEADS ||
        hd != HEAD_DIM || ffn != FFN_DIM || ck != CONV_K) return -3;

    size_t off = 24u;
    size_t emb_el = (size_t)V_SIZE * (size_t)D_MODEL;
    E_sc = (const u_u16  *)(model_buf + off); off += (emb_el / Q_GRP) * 2u;
    E_q8 = (const int8_t *)(model_buf + off); off += emb_el;
    norm_f_ptr = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;

    static const int mr[6] = { QKV_DIM, Z_DIM,   D_MODEL, FFN_DIM, FFN_DIM, D_MODEL };
    static const int mc[6] = { D_MODEL, D_MODEL, Z_DIM,   D_MODEL, D_MODEL, FFN_DIM };

    for (int l = 0; l < N_LAYERS; l++) {
        L[l].in_ln    = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
        L[l].post_ln  = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
        L[l].conv_w   = (const u_f32 *)(model_buf + off); off += (size_t)(QKV_DIM * CONV_K) * 4u;
        L[l].a_exp    = (const u_f32 *)(model_buf + off); off += (size_t)N_HEADS * 4u;
        L[l].dt_b     = (const u_f32 *)(model_buf + off); off += (size_t)N_HEADS * 4u;
        L[l].gnorm_w  = (const u_f32 *)(model_buf + off); off += (size_t)HEAD_DIM * 4u;
        L[l].proj_a_w = (const u_f32 *)(model_buf + off); off += (size_t)(N_HEADS * D_MODEL) * 4u;
        L[l].proj_b_w = (const u_f32 *)(model_buf + off); off += (size_t)(N_HEADS * D_MODEL) * 4u;
        L[l].beta_scale = *(const u_f32 *)(model_buf + off); off += 4u;

        for (int m = 0; m < 6; m++) {
            size_t nel = (size_t)mr[m] * (size_t)mc[m];
            L[l].sc[m] = (const u_u16   *)(model_buf + off); off += (nel / Q_GRP) * 2u;
            L[l].pk[m] = (const uint8_t *)(model_buf + off); off += (nel / 2u);
        }
    }

    if (off > (size_t)byte_len) return -4;
    model_ready = 1;
    reset_state();
    return 0;
}

static float x_buf[D_MODEL], h_buf[D_MODEL];
static float raw_qkv_buf[QKV_DIM], qkv_buf[QKV_DIM], z_buf[Z_DIM], y_buf[Z_DIM], y_o_buf[D_MODEL];
static float ff_g_buf[FFN_DIM], ff_u_buf[FFN_DIM], ff_o_buf[D_MODEL];

WASM_EXPORT int32_t step_token(int32_t tok, int32_t compute_logits) {
    if (!model_ready || tok < 0 || tok >= V_SIZE) return -1;

    float *x = x_buf, *h = h_buf;
    load_emb_q8(tok, x);

    const float q_scale = 0.08838834764831845f; /* 1.0 / sqrt(128.0) */
    float sum_alpha = 0.0f, sum_long = 0.0f, sum_beta = 0.0f, max_beta = 0.0f;

    for (int l = 0; l < N_LAYERS; l++) {
        rmsnorm_f32(x, L[l].in_ln, h, D_MODEL);

        /* 1. in_proj_qkv + Causal Depthwise Conv1D (K=4) + SiLU */
        matvec_q4_simd4(L[l].sc[0], L[l].pk[0], h, raw_qkv_buf, QKV_DIM, D_MODEL);
        for (int c = 0; c < QKV_DIM; c++) {
            float *cb = conv_buf[l][c];
            cb[0] = cb[1]; cb[1] = cb[2]; cb[2] = cb[3]; cb[3] = raw_qkv_buf[c];
            const u_f32 *cw = L[l].conv_w + (size_t)c * CONV_K;
            float s = cw[0]*cb[0] + cw[1]*cb[1] + cw[2]*cb[2] + cw[3]*cb[3];
            qkv_buf[c] = fast_siluf(s);
        }

        /* 2. in_proj_z, in_proj_a, in_proj_b */
        matvec_q4_simd4(L[l].sc[1], L[l].pk[1], h, z_buf, Z_DIM, D_MODEL);
        float a_v[N_HEADS], b_v[N_HEADS];
        for (int hh = 0; hh < N_HEADS; hh++) {
            const u_f32 *wa = L[l].proj_a_w + (size_t)hh * D_MODEL;
            const u_f32 *wb = L[l].proj_b_w + (size_t)hh * D_MODEL;
            v128_t acc_a = wasm_f32x4_splat(0.0f);
            v128_t acc_b = wasm_f32x4_splat(0.0f);
            for (int d = 0; d < D_MODEL; d += 4) {
                v128_t hv = wasm_v128_load(h + d);
                acc_a = wasm_f32x4_add(acc_a, wasm_f32x4_mul(wasm_v128_load(wa + d), hv));
                acc_b = wasm_f32x4_add(acc_b, wasm_f32x4_mul(wasm_v128_load(wb + d), hv));
            }
            a_v[hh] = hsum4(acc_a);
            b_v[hh] = hsum4(acc_b);
        }

        /* 3. Pure Adel-DH / GDN Matrix-State Update (16 heads x 128 x 128) */
        float *q_all = qkv_buf;
        float *k_all = qkv_buf + Z_DIM;
        float *v_all = qkv_buf + 2 * Z_DIM;

        for (int hh = 0; hh < N_HEADS; hh++) {
            float *qh = q_all + hh * HEAD_DIM;
            float *kh = k_all + hh * HEAD_DIM;
            float *vh = v_all + hh * HEAD_DIM;
            float *zh = z_buf + hh * HEAD_DIM;
            float *yh = y_buf + hh * HEAD_DIM;

            v128_t vnq = wasm_f32x4_splat(0.0f);
            v128_t vnk = wasm_f32x4_splat(0.0f);
            for (int d = 0; d < HEAD_DIM; d += 4) {
                v128_t qv = wasm_v128_load(qh + d);
                v128_t kv = wasm_v128_load(kh + d);
                vnq = wasm_f32x4_add(vnq, wasm_f32x4_mul(qv, qv));
                vnk = wasm_f32x4_add(vnk, wasm_f32x4_mul(kv, kv));
            }
            float iq = q_scale / __builtin_sqrtf(hsum4(vnq) + 1e-6f);
            float ik = 1.0f    / __builtin_sqrtf(hsum4(vnk) + 1e-6f);
            v128_t viq = wasm_f32x4_splat(iq);
            v128_t vik = wasm_f32x4_splat(ik);
            for (int d = 0; d < HEAD_DIM; d += 4) {
                wasm_v128_store(qh + d, wasm_f32x4_mul(wasm_v128_load(qh + d), viq));
                wasm_v128_store(kh + d, wasm_f32x4_mul(wasm_v128_load(kh + d), vik));
            }

            float sp    = fast_softplusf(a_v[hh] + L[l].dt_b[hh]);
            float alpha = fast_expf(-L[l].a_exp[hh] * sp);
            float beta  = L[l].beta_scale * fast_sigmoidf(b_v[hh]);
            sum_alpha += alpha;
            if (alpha > 0.90f) sum_long += alpha;
            sum_beta  += beta;
            if (beta > max_beta) max_beta = beta;

            v128_t valpha = wasm_f32x4_splat(alpha);
            for (int i = 0; i < HEAD_DIM; i++) {
                float *row = S_state[l][hh][i];
                v128_t vsk = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < HEAD_DIM; j += 4) {
                    v128_t sv = wasm_f32x4_mul(wasm_v128_load(row + j), valpha);
                    wasm_v128_store(row + j, sv);
                    vsk = wasm_f32x4_add(vsk, wasm_f32x4_mul(sv, wasm_v128_load(kh + j)));
                }
                v128_t vdl = wasm_f32x4_splat(beta * (vh[i] - hsum4(vsk)));
                v128_t vyi = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < HEAD_DIM; j += 4) {
                    v128_t nv = wasm_f32x4_add(wasm_v128_load(row + j), wasm_f32x4_mul(vdl, wasm_v128_load(kh + j)));
                    wasm_v128_store(row + j, nv);
                    vyi = wasm_f32x4_add(vyi, wasm_f32x4_mul(nv, wasm_v128_load(qh + j)));
                }
                yh[i] = hsum4(vyi);
            }

            /* Qwen3_5RMSNormGated per head: rmsnorm(yh, gnorm_w) * silu(zh) */
            v128_t yss = wasm_f32x4_splat(0.0f);
            for (int d = 0; d < HEAD_DIM; d += 4) {
                v128_t yv = wasm_v128_load(yh + d);
                yss = wasm_f32x4_add(yss, wasm_f32x4_mul(yv, yv));
            }
            float yinv = 1.0f / __builtin_sqrtf(hsum4(yss) / (float)HEAD_DIM + 1e-6f);
            for (int d = 0; d < HEAD_DIM; d++) {
                yh[d] = yh[d] * yinv * L[l].gnorm_w[d] * fast_siluf(zh[d]);
            }
        }

        matvec_q4_simd4(L[l].sc[2], L[l].pk[2], y_buf, y_o_buf, D_MODEL, Z_DIM);
        for (int d = 0; d < D_MODEL; d += 4)
            wasm_v128_store(x + d, wasm_f32x4_add(wasm_v128_load(x + d), wasm_v128_load(y_o_buf + d)));

        /* 4. Exact Transferred SwiGLU FFN */
        rmsnorm_f32(x, L[l].post_ln, h, D_MODEL);
        matvec_q4_simd4(L[l].sc[3], L[l].pk[3], h, ff_g_buf, FFN_DIM, D_MODEL);
        matvec_q4_simd4(L[l].sc[4], L[l].pk[4], h, ff_u_buf, FFN_DIM, D_MODEL);
        for (int d = 0; d < FFN_DIM; d++) ff_g_buf[d] = fast_siluf(ff_g_buf[d]) * ff_u_buf[d];
        matvec_q4_simd4(L[l].sc[5], L[l].pk[5], ff_g_buf, ff_o_buf, D_MODEL, FFN_DIM);
        for (int d = 0; d < D_MODEL; d += 4)
            wasm_v128_store(x + d, wasm_f32x4_add(wasm_v128_load(x + d), wasm_v128_load(ff_o_buf + d)));
    }

    step_count++;
    telemetry[0] = (float)step_count;
    telemetry[1] = sum_alpha / (float)(N_LAYERS * N_HEADS);
    telemetry[2] = sum_long  / (float)(N_LAYERS * N_HEADS);
    telemetry[3] = max_beta;
    telemetry[4] = sum_beta  / (float)(N_LAYERS * N_HEADS);
    telemetry[5] = (float)(N_LAYERS * (N_HEADS * HEAD_DIM * HEAD_DIM * 4 + QKV_DIM * CONV_K * 4));

    if (!compute_logits) return 0;

    rmsnorm_f32(x, norm_f_ptr, h, D_MODEL);
    matvec_q8_simd4(E_sc, E_q8, h, logits_buf, V_SIZE, D_MODEL);

    int32_t best_id = 0;
    float best_v = -1e30f;
    for (int v = 0; v < V_SIZE; v++) {
        if (logits_buf[v] > best_v) { best_v = logits_buf[v]; best_id = v; }
    }
    return best_id;
}

static inline float randu_w(void) {
    uint32_t x = prng_s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    prng_s = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

WASM_EXPORT int32_t sample_next(float temp, int32_t top_k, float top_p, float rep_penalty, uint32_t seed, int32_t eos_id, int32_t eot_id, int32_t allow_eos) {
    if (seed != 0u) prng_s = seed;
    if (temp < 0.05f) temp = 0.05f;
    if (top_k < 1) top_k = 1;
    if (top_k > 48) top_k = 48;
    if (top_p < 0.1f) top_p = 0.1f;
    if (top_p > 1.0f) top_p = 1.0f;

    static float work[V_SIZE];
    float mx = -1e30f;
    int n_rec = recent_len < 96 ? recent_len : 96;

    for (int v = 0; v < V_SIZE; v++) {
        float lg = logits_buf[v];
        if (!allow_eos && (v == eos_id || v == eot_id)) {
            lg = -1e20f;
        } else if (rep_penalty > 1.0f) {
            int seen = 0;
            for (int r = 0; r < n_rec; r++) {
                if (recent_toks[(recent_len - 1 - r) & 127] == v) { seen = 1; break; }
            }
            if (seen) lg = (lg > 0.0f) ? (lg / rep_penalty) : (lg * rep_penalty);
        }
        work[v] = lg;
        if (lg > mx) mx = lg;
    }

    int32_t tk_id[48];
    float   tk_val[48];
    for (int k = 0; k < top_k; k++) { tk_id[k] = 0; tk_val[k] = -1e30f; }

    float full_sum = 0.0f;
    for (int v = 0; v < V_SIZE; v++) {
        float val = work[v];
        if (val < -1e15f) continue;
        full_sum += fast_expf((val - mx) / temp);
        if (val > tk_val[top_k - 1]) {
            int j = top_k - 1;
            while (j > 0 && val > tk_val[j - 1]) {
                tk_val[j] = tk_val[j - 1]; tk_id[j] = tk_id[j - 1]; j--;
            }
            tk_val[j] = val; tk_id[j] = v;
        }
    }

    float inv_full = 1.0f / (full_sum + 1e-9f);
    float p_sub[48];
    float cum = 0.0f, sub_sum = 0.0f;
    int eff_k = 0;
    float ent = 0.0f;
    for (int k = 0; k < top_k; k++) {
        float pk = fast_expf((tk_val[k] - mx) / temp) * inv_full;
        if (pk > 1e-7f) ent -= pk * fast_log2f(pk);
        if (k < 5) { top5_ids[k] = tk_id[k]; top5_probs[k] = pk; }
        if (eff_k == 0 || cum < top_p) {
            p_sub[eff_k++] = pk;
            sub_sum += pk;
        }
        cum += pk;
    }
    telemetry[6] = top5_probs[0];
    telemetry[7] = ent;

    float u = randu_w() * sub_sum;
    float acc = 0.0f;
    int32_t chosen = tk_id[0];
    for (int k = 0; k < eff_k; k++) {
        acc += p_sub[k];
        if (u <= acc) { chosen = tk_id[k]; break; }
    }
    recent_toks[recent_len & 127] = chosen;
    recent_len++;
    return chosen;
}
