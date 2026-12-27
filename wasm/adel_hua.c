/*
 * Adel-Hua v1 (ADH1) — Freestanding C99 -> wasm32 Engine (ZERO libc, ZERO JS imports!)
 * 470.49 KiB 1.58-bit Wavelet-Isometric Rectified Flow Image Generator & Editor (32x32 RGB)
 *   - Exact 2D Orthogonal Haar Wavelet Space (32x32x3 <-> 16x16x12, 0 B VAE, PSNR = inf)
 *   - 3-Level Wavelet U-Flow: 16x16 (C=64) <-> 8x8 (C=128, Axial Mix) <-> 4x4 (C=192, Global Mix)
 *   - Exact SO(4)^(C/4) 6-Givens Isometric Channel Rotations (||Q^T Q - I|| < 1e-6)
 *   - BitNet b1.58 Ternary Linear (1,548,288 trits packed base-3 5/byte) + 86,028 FP16 params
 *   - Native Built-in Image Generation (Euler/Heun 1-8 steps), Mask Inpainting,
 *     Exact ODE Flow Inversion & Semantic Class Editing, and Sketch-to-Image!
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define C0 64
#define C1 128
#define C2 192
#define N0 2
#define N1 2
#define N2 3
#define C_EMB 128
#define NUM_CLS 11
#define FFN_M 2

#define MAX_MODEL_BYTES 524288
#define MAX_TERN 1548288
#define MAX_FP16 86028

/* ---------------- Freestanding Math (zero libc) ---------------- */
static inline float fabsf_c(float x) { return x < 0.0f ? -x : x; }
static inline float fast_sqrtf(float x) { return (x <= 0.0f) ? 0.0f : __builtin_sqrtf(x); }

static float fast_expf(float x) {
    if (x > 88.0f) return 1.65163625e38f;
    if (x < -88.0f) return 0.0f;
    const float LOG2E  = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286068203094172e-6f;
    float kf = x * LOG2E;
    int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = (x - (float)k * LN2_HI) - (float)k * LN2_LO;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)(k + 127) << 23;
    return p * sc.f;
}

static float fast_logf(float x) {
    if (x <= 1e-30f) return -69.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float ln_m = 2.0f * y * (1.0f + y2 * (0.33333333f + y2 * (0.2f + y2 * 0.14285714f)));
    return (float)e * 0.69314718f + ln_m;
}

/* Accurate sin/cos via quadrant reduction (max abs error < 3e-7) */
static void fast_sincosf(float x, float *s_out, float *c_out) {
    const float INV_HALF_PI = 0.6366197723675814f;
    const float HALF_PI_HI  = 1.5707963267948966f;
    float qf = x * INV_HALF_PI;
    int32_t q = (int32_t)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
    float r = x - (float)q * HALF_PI_HI;
    float r2 = r * r;
    float s = r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333331f + r2 * (-0.000198409f + r2 * 2.7526e-6f))));
    float c = 1.0f + r2 * (-0.5f + r2 * (0.041666664f + r2 * (-0.001388886f + r2 * 2.48015e-5f)));
    switch (q & 3) {
        case 0: *s_out =  s; *c_out =  c; break;
        case 1: *s_out =  c; *c_out = -s; break;
        case 2: *s_out = -s; *c_out = -c; break;
        default:*s_out = -c; *c_out =  s; break;
    }
}

static inline float silu_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return 0.0f;
    return x / (1.0f + fast_expf(-x));
}

/* Exact IEEE-754 binary16 -> float32 decode */
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    union { uint32_t u; float f; } out;
    if (exp == 0) {
        if (mant == 0) { out.u = sign; return out.f; }
        /* Subnormal */
        float val = (float)mant * 5.960464477539063e-8f; /* 2^-24 */
        return sign ? -val : val;
    } else if (exp == 31) {
        out.u = sign | 0x7F800000u | (mant << 13);
        return out.f;
    }
    out.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return out.f;
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

/* Deterministic PRNG (xoshiro/LCG + Box-Muller Gaussian) */
static uint32_t rng_state = 2026u;
static void rng_seed(uint32_t s) {
    s ^= 0x9E3779B9u;
    s *= 0x85EBCA6Bu;
    s ^= s >> 13;
    s *= 0xC2B2AE35u;
    s ^= s >> 16;
    rng_state = s ? s : 2026u;
}
static float rng_u01(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return (float)((x >> 8) + 1u) * (1.0f / 16777217.0f);
}
static void fill_randn(float *dst, int32_t n) {
    const float TWO_PI = 6.283185307179586f;
    for (int32_t i = 0; i < n; i += 2) {
        float u1 = rng_u01();
        float u2 = rng_u01();
        float r = fast_sqrtf(-2.0f * fast_logf(u1));
        float s, c;
        fast_sincosf(TWO_PI * u2, &s, &c);
        dst[i] = r * c;
        if (i + 1 < n) dst[i + 1] = r * s;
    }
}

/* ---------------- Model Storage & Weight Views ---------------- */
static uint8_t model_buf[MAX_MODEL_BYTES];
static int8_t  tern_pool[MAX_TERN];
static float   fp_pool[MAX_FP16];
static int32_t model_ready = 0;

typedef struct {
    const int8_t *w;     /* [out_f * in_f] in {-1, 0, +1} */
    const float  *alpha; /* [out_f] */
    const float  *bias;  /* [out_f] */
    int32_t in_f, out_f;
} TLinView;

typedef struct {
    int32_t c, spatial_mode; /* 0:none, 1:axial8, 2:global4 */
    const float *norm1;
    TLinView ada;
    const float *dw_w, *dw_b;
    const float *so4_base, *so4_time;
    const float *sp_a, *sp_b; /* axial8: w_row, w_col; global4: w_sp, NULL */
    const float *norm2;
    TLinView ffn_up, ffn_down;
} BlockView;

static struct {
    const float *t_fc1_w, *t_fc1_b, *t_fc2_w, *t_fc2_b, *cls_emb;
    const float *stem_w, *stem_b, *pos_y, *pos_x;
    BlockView enc0[N0], enc1[N1], mid[N2], dec1[N1], dec0[N0];
    TLinView down0, down1, up1, up0;
    const float *skip_gate1, *skip_gate0;
    const float *head_norm, *head_w, *head_b;
} M;

/* Activation Scratch Buffers (reused across calls, zero malloc!) */
static float act_a[C0 * 4 * 256]; /* 65,536 floats = 256 KiB */
static float act_b[C0 * 4 * 256];
static float act_u[C2 * 256];     /* 49,152 floats */
static float act_h[C2 * FFN_M * 64]; /* max: C0*2*256=32768, C1*2*64=16384, C2*2*16=6144 */
static float skip0_buf[C0 * 256]; /* 16,384 floats */
static float skip1_buf[C1 * 64];  /* 8,192 floats */

/* Public I/O Buffers */
static float   io_input_rgb[3 * 32 * 32];  /* [-1, 1] CHW */
static float   io_mask[32 * 32];           /* [0, 1] HW (1=inpaint) */
static float   io_out_rgb[3 * 32 * 32];    /* [-1, 1] CHW */
static uint8_t io_out_rgba[32 * 32 * 4];   /* [0, 255] HWC RGBA for Canvas */
static float   io_vel[12 * 16 * 16];       /* Haar velocity / golden buffer */
static float   io_x0_h[12 * 16 * 16];
static float   io_z_h[12 * 16 * 16];
static float   io_x_h[12 * 16 * 16];
static float   io_v0[12 * 16 * 16];
static float   io_v1[12 * 16 * 16];
static float   io_xtmp[12 * 16 * 16];
static float   telemetry[16];
static float   max_so4_drift = 0.0f;

/* ---------------- Pointer Binding on ADH1 Init ---------------- */
static int32_t t_cur_init, f_cur_init;

static const float *bind_fp(int32_t n) {
    const float *p = fp_pool + f_cur_init;
    f_cur_init += n;
    return p;
}
static void bind_tlin(TLinView *tl, int32_t in_f, int32_t out_f) {
    tl->in_f = in_f;
    tl->out_f = out_f;
    tl->w = tern_pool + t_cur_init;
    t_cur_init += in_f * out_f;
    tl->alpha = bind_fp(out_f);
    tl->bias  = bind_fp(out_f);
}
static void bind_block(BlockView *b, int32_t c, int32_t sp_mode) {
    b->c = c;
    b->spatial_mode = sp_mode;
    b->norm1 = bind_fp(c);
    bind_tlin(&b->ada, C_EMB, 3 * c);
    b->dw_w = bind_fp(c * 9);
    b->dw_b = bind_fp(c);
    b->so4_base = bind_fp((c / 4) * 6);
    b->so4_time = bind_fp((c / 4) * 6);
    if (sp_mode == 1) {
        b->sp_a = bind_fp(4 * 8 * 8);
        b->sp_b = bind_fp(4 * 8 * 8);
    } else if (sp_mode == 2) {
        b->sp_a = bind_fp(4 * 16 * 16);
        b->sp_b = NULL;
    } else {
        b->sp_a = NULL;
        b->sp_b = NULL;
    }
    b->norm2 = bind_fp(c);
    bind_tlin(&b->ffn_up, c, c * FFN_M);
    bind_tlin(&b->ffn_down, c * FFN_M, c);
}

WASM_EXPORT int32_t init_model(int32_t n_bytes) {
    if (n_bytes < 64 || n_bytes > MAX_MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' || model_buf[2] != 'H' || model_buf[3] != '1') return -2;
    uint32_t c0 = read_u32(model_buf + 8);
    uint32_t c1 = read_u32(model_buf + 12);
    uint32_t c2 = read_u32(model_buf + 16);
    uint32_t n_tern = read_u32(model_buf + 44);
    uint32_t n_fp16 = read_u32(model_buf + 48);
    if (c0 != C0 || c1 != C1 || c2 != C2 || n_tern != MAX_TERN || n_fp16 != MAX_FP16) return -3;

    uint32_t n_packed = (n_tern + 4u) / 5u;
    uint32_t align_pad = (4u - (n_packed % 4u)) % 4u;
    uint32_t f_off = 64u + n_packed + align_pad;
    if ((int32_t)(f_off + n_fp16 * 2u) > n_bytes) return -4;

    /* Unpack base-3 ternary weights (5 trits/byte) */
    const uint8_t *p = model_buf + 64;
    uint32_t idx = 0;
    for (uint32_t i = 0; i < n_packed; i++) {
        uint32_t v = p[i];
        for (int k = 0; k < 5 && idx < n_tern; k++, idx++) {
            uint32_t q = v / 3u;
            uint32_t r = v - q * 3u;
            tern_pool[idx] = (int8_t)((int32_t)r - 1);
            v = q;
        }
    }
    /* Decode IEEE-754 FP16 weights */
    const uint8_t *fp_src = model_buf + f_off;
    for (uint32_t i = 0; i < n_fp16; i++) {
        fp_pool[i] = fp16_to_f32(read_u16(fp_src + i * 2u));
    }

    t_cur_init = 0;
    f_cur_init = 0;
    M.t_fc1_w = bind_fp(C_EMB * 64);
    M.t_fc1_b = bind_fp(C_EMB);
    M.t_fc2_w = bind_fp(C_EMB * C_EMB);
    M.t_fc2_b = bind_fp(C_EMB);
    M.cls_emb = bind_fp(NUM_CLS * C_EMB);
    M.stem_w  = bind_fp(C0 * 12 * 9);
    M.stem_b  = bind_fp(C0);
    M.pos_y   = bind_fp(C0 * 16);
    M.pos_x   = bind_fp(C0 * 16);
    for (int i = 0; i < N0; i++) bind_block(&M.enc0[i], C0, 0);
    bind_tlin(&M.down0, 4 * C0, C1);
    for (int i = 0; i < N1; i++) bind_block(&M.enc1[i], C1, 1);
    bind_tlin(&M.down1, 4 * C1, C2);
    for (int i = 0; i < N2; i++) bind_block(&M.mid[i], C2, 2);
    bind_tlin(&M.up1, C2, 4 * C1);
    M.skip_gate1 = bind_fp(C1);
    for (int i = 0; i < N1; i++) bind_block(&M.dec1[i], C1, 1);
    bind_tlin(&M.up0, C1, 4 * C0);
    M.skip_gate0 = bind_fp(C0);
    for (int i = 0; i < N0; i++) bind_block(&M.dec0[i], C0, 0);
    M.head_norm = bind_fp(C0);
    M.head_w    = bind_fp(12 * C0 * 9);
    M.head_b    = bind_fp(12);

    if (t_cur_init != MAX_TERN || f_cur_init != MAX_FP16) return -5;
    model_ready = 1;
    telemetry[0] = (float)(MAX_TERN + MAX_FP16);
    telemetry[1] = (float)n_bytes;
    telemetry[2] = (float)MAX_TERN;
    telemetry[3] = (float)MAX_FP16;
    telemetry[6] = (float)(sizeof(tern_pool) + sizeof(fp_pool) + sizeof(act_a) * 2);
    return 0;
}

/* ---------------- Core Neural Primitives ---------------- */
static void haar2d_fwd_c(const float *x, float *out, int32_t C, int32_t H, int32_t W) {
    int32_t H2 = H >> 1, W2 = W >> 1;
    int32_t S = H * W, S2 = H2 * W2;
    for (int32_t c = 0; c < C; c++) {
        const float *xc = x + c * S;
        float *o0 = out + (c * 4 + 0) * S2;
        float *o1 = out + (c * 4 + 1) * S2;
        float *o2 = out + (c * 4 + 2) * S2;
        float *o3 = out + (c * 4 + 3) * S2;
        for (int32_t y = 0; y < H2; y++) {
            const float *r0 = xc + (y * 2) * W;
            const float *r1 = r0 + W;
            for (int32_t x_ = 0; x_ < W2; x_++) {
                float a = r0[x_ * 2], b = r0[x_ * 2 + 1];
                float cv = r1[x_ * 2], d = r1[x_ * 2 + 1];
                int32_t idx = y * W2 + x_;
                o0[idx] = 0.5f * (a + b + cv + d);
                o1[idx] = 0.5f * (a + b - cv - d);
                o2[idx] = 0.5f * (a - b + cv - d);
                o3[idx] = 0.5f * (a - b - cv + d);
            }
        }
    }
}

static void haar2d_inv_c(const float *w_in, float *out, int32_t C, int32_t H2, int32_t W2) {
    int32_t H = H2 << 1, W = W2 << 1;
    int32_t S = H * W, S2 = H2 * W2;
    for (int32_t c = 0; c < C; c++) {
        const float *i0 = w_in + (c * 4 + 0) * S2;
        const float *i1 = w_in + (c * 4 + 1) * S2;
        const float *i2 = w_in + (c * 4 + 2) * S2;
        const float *i3 = w_in + (c * 4 + 3) * S2;
        float *oc = out + c * S;
        for (int32_t y = 0; y < H2; y++) {
            float *r0 = oc + (y * 2) * W;
            float *r1 = r0 + W;
            for (int32_t x_ = 0; x_ < W2; x_++) {
                int32_t idx = y * W2 + x_;
                float ll = i0[idx], lh = i1[idx], hl = i2[idx], hh = i3[idx];
                r0[x_ * 2]     = 0.5f * (ll + lh + hl + hh);
                r0[x_ * 2 + 1] = 0.5f * (ll + lh - hl - hh);
                r1[x_ * 2]     = 0.5f * (ll - lh + hl - hh);
                r1[x_ * 2 + 1] = 0.5f * (ll - lh - hl + hh);
            }
        }
    }
}

static void conv3x3_fp(const float *x, const float *w, const float *b, float *y, int32_t Ci, int32_t Co, int32_t H, int32_t W) {
    int32_t S = H * W;
    for (int32_t o = 0; o < Co; o++) {
        float *yo = y + o * S;
        float bo = b[o];
        for (int32_t i = 0; i < S; i++) yo[i] = bo;
        for (int32_t ci = 0; ci < Ci; ci++) {
            const float *xi = x + ci * S;
            const float *k = w + (o * Ci + ci) * 9;
            for (int32_t r = 0; r < H; r++) {
                for (int32_t c = 0; c < W; c++) {
                    float acc = 0.0f;
                    for (int32_t ky = -1; ky <= 1; ky++) {
                        int32_t ry = r + ky;
                        if (ry < 0 || ry >= H) continue;
                        for (int32_t kx = -1; kx <= 1; kx++) {
                            int32_t cx = c + kx;
                            if (cx < 0 || cx >= W) continue;
                            acc += xi[ry * W + cx] * k[(ky + 1) * 3 + (kx + 1)];
                        }
                    }
                    yo[r * W + c] += acc;
                }
            }
        }
    }
}

static void dwconv3x3_fp(const float *x, const float *w, const float *b, float *y, int32_t C, int32_t H, int32_t W) {
    int32_t S = H * W;
    for (int32_t ch = 0; ch < C; ch++) {
        const float *xc = x + ch * S;
        const float *k = w + ch * 9;
        float *yc = y + ch * S;
        float bc = b[ch];
        for (int32_t r = 0; r < H; r++) {
            for (int32_t c = 0; c < W; c++) {
                float acc = bc;
                for (int32_t ky = -1; ky <= 1; ky++) {
                    int32_t ry = r + ky;
                    if (ry < 0 || ry >= H) continue;
                    for (int32_t kx = -1; kx <= 1; kx++) {
                        int32_t cx = c + kx;
                        if (cx < 0 || cx >= W) continue;
                        acc += xc[ry * W + cx] * k[(ky + 1) * 3 + (kx + 1)];
                    }
                }
                yc[r * W + c] = acc;
            }
        }
    }
}

static void tlin_vec(const TLinView *tl, const float *x, float *y) {
    int32_t I = tl->in_f, O = tl->out_f;
    for (int32_t o = 0; o < O; o++) {
        const int8_t *wo = tl->w + o * I;
        float acc = 0.0f;
        for (int32_t i = 0; i < I; i++) {
            int8_t tr = wo[i];
            if (tr > 0) acc += x[i];
            else if (tr < 0) acc -= x[i];
        }
        y[o] = acc * tl->alpha[o] + tl->bias[o];
    }
}

/* Fast spatial 1x1 Ternary Conv: x [Ci, S] -> y [Co, S] with optional SiLU */
static void tlin_1x1(const TLinView *tl, const float *x, float *y, int32_t S, int32_t apply_silu) {
    int32_t I = tl->in_f, O = tl->out_f;
    for (int32_t o = 0; o < O; o++) {
        const int8_t *wo = tl->w + o * I;
        float *yo = y + o * S;
        for (int32_t s = 0; s < S; s++) yo[s] = 0.0f;
        for (int32_t i = 0; i < I; i++) {
            int8_t tr = wo[i];
            if (tr == 0) continue;
            const float *xi = x + i * S;
            if (tr > 0) {
                for (int32_t s = 0; s < S; s++) yo[s] += xi[s];
            } else {
                for (int32_t s = 0; s < S; s++) yo[s] -= xi[s];
            }
        }
        float a = tl->alpha[o], b = tl->bias[o];
        if (apply_silu) {
            for (int32_t s = 0; s < S; s++) yo[s] = silu_f(yo[s] * a + b);
        } else {
            for (int32_t s = 0; s < S; s++) yo[s] = yo[s] * a + b;
        }
    }
}

static void rmsnorm2d(const float *x, const float *w, float *y, int32_t C, int32_t S) {
    float invC = 1.0f / (float)C;
    for (int32_t s = 0; s < S; s++) {
        float ss = 0.0f;
        for (int32_t c = 0; c < C; c++) {
            float v = x[c * S + s];
            ss += v * v;
        }
        float inv = 1.0f / fast_sqrtf(ss * invC + 1e-5f);
        for (int32_t c = 0; c < C; c++) {
            y[c * S + s] = x[c * S + s] * inv * w[c];
        }
    }
}

/* Exact SO(4)^(C/4) 6-Givens Isometric Rotation */
static void apply_so4(float *x, const float *tb, const float *tt, float t, int32_t C, int32_t S) {
    static const int P0[6] = {0, 0, 0, 1, 1, 2};
    static const int P1[6] = {1, 2, 3, 2, 3, 3};
    int32_t G = C / 4;
    for (int32_t g = 0; g < G; g++) {
        float Q[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
        const float *b = tb + g * 6;
        const float *tm = tt + g * 6;
        for (int k = 0; k < 6; k++) {
            float ang = b[k] + t * tm[k];
            float sv, cv;
            fast_sincosf(ang, &sv, &cv);
            int i = P0[k], j = P1[k];
            for (int col = 0; col < 4; col++) {
                float qi = Q[i][col], qj = Q[j][col];
                Q[i][col] = cv * qi - sv * qj;
                Q[j][col] = sv * qi + cv * qj;
            }
        }
        /* Audit exact orthogonality drift ||Q^T Q - I||_max on first group */
        if (g == 0) {
            for (int r = 0; r < 4; r++) {
                for (int col = 0; col < 4; col++) {
                    float d = 0.0f;
                    for (int k = 0; k < 4; k++) d += Q[k][r] * Q[k][col];
                    float err = fabsf_c(d - (r == col ? 1.0f : 0.0f));
                    if (err > max_so4_drift) max_so4_drift = err;
                }
            }
        }
        float *x0 = x + (g * 4 + 0) * S;
        float *x1 = x + (g * 4 + 1) * S;
        float *x2 = x + (g * 4 + 2) * S;
        float *x3 = x + (g * 4 + 3) * S;
        for (int32_t s = 0; s < S; s++) {
            float v0 = x0[s], v1 = x1[s], v2 = x2[s], v3 = x3[s];
            x0[s] = Q[0][0]*v0 + Q[0][1]*v1 + Q[0][2]*v2 + Q[0][3]*v3;
            x1[s] = Q[1][0]*v0 + Q[1][1]*v1 + Q[1][2]*v2 + Q[1][3]*v3;
            x2[s] = Q[2][0]*v0 + Q[2][1]*v1 + Q[2][2]*v2 + Q[2][3]*v3;
            x3[s] = Q[3][0]*v0 + Q[3][1]*v1 + Q[3][2]*v2 + Q[3][3]*v3;
        }
    }
}

static void run_block(const BlockView *b, float *x, const float *e, float t, int32_t H, int32_t W) {
    int32_t C = b->c, S = H * W;
    float mod[3 * C2];
    tlin_vec(&b->ada, e, mod);
    const float *sc = mod;
    const float *sh = mod + C;
    const float *gt = mod + 2 * C;

    /* norm1 + AdaLN -> act_u */
    rmsnorm2d(x, b->norm1, act_u, C, S);
    for (int32_t c = 0; c < C; c++) {
        float sc_c = 1.0f + sc[c], sh_c = sh[c];
        float *uc = act_u + c * S;
        for (int32_t s = 0; s < S; s++) uc[s] = uc[s] * sc_c + sh_c;
    }

    /* DWConv3x3: act_u -> act_h (reuse act_h temporarily as [C, S]) */
    dwconv3x3_fp(act_u, b->dw_w, b->dw_b, act_h, C, H, W);
    /* SO(4) in-place on act_h */
    apply_so4(act_h, b->so4_base, b->so4_time, t, C, S);

    /* Optional Axial8 or Global4 Spatial Mix -> act_u */
    if (b->spatial_mode == 1) {
        int32_t cg = C / 4;
        for (int32_t g = 0; g < 4; g++) {
            const float *wr = b->sp_a + g * 64;
            const float *wc = b->sp_b + g * 64;
            for (int32_t ci = 0; ci < cg; ci++) {
                int32_t ch = g * cg + ci;
                const float *src = act_h + ch * 64;
                float *dst = act_u + ch * 64;
                for (int32_t y = 0; y < 8; y++) {
                    for (int32_t xv = 0; xv < 8; xv++) {
                        float acc = src[y * 8 + xv];
                        for (int32_t k = 0; k < 8; k++) {
                            acc += wr[xv * 8 + k] * src[y * 8 + k];
                            acc += wc[y * 8 + k] * src[k * 8 + xv];
                        }
                        dst[y * 8 + xv] = acc;
                    }
                }
            }
        }
    } else if (b->spatial_mode == 2) {
        int32_t cg = C / 4;
        for (int32_t g = 0; g < 4; g++) {
            const float *ws = b->sp_a + g * 256;
            for (int32_t ci = 0; ci < cg; ci++) {
                int32_t ch = g * cg + ci;
                const float *src = act_h + ch * 16;
                float *dst = act_u + ch * 16;
                for (int32_t i = 0; i < 16; i++) {
                    float acc = src[i];
                    const float *wi = ws + i * 16;
                    for (int32_t j = 0; j < 16; j++) acc += wi[j] * src[j];
                    dst[i] = acc;
                }
            }
        }
    } else {
        for (int32_t i = 0; i < C * S; i++) act_u[i] = act_h[i];
    }

    /* norm2: act_u -> act_u (in-place safe per pixel) */
    rmsnorm2d(act_u, b->norm2, act_u, C, S);

    /* 1.58-bit FFN: act_u [C, S] -> act_h [2C, S] (SiLU) -> act_u [C, S] */
    tlin_1x1(&b->ffn_up, act_u, act_h, S, 1);
    tlin_1x1(&b->ffn_down, act_h, act_u, S, 0);

    /* Gated residual */
    for (int32_t c = 0; c < C; c++) {
        float gc = gt[c];
        float *xc = x + c * S;
        const float *oc = act_u + c * S;
        for (int32_t s = 0; s < S; s++) xc[s] += gc * oc[s];
    }
}

static void forward_velocity(const float *x_haar, float t, int32_t cls_id, float *v_out) {
    /* 1) Time Fourier + MLP + Class Emb -> e[128] */
    float tf[64], h1[C_EMB], e[C_EMB];
    const float LOG10000 = 9.210340371976184f;
    for (int32_t i = 0; i < 32; i++) {
        float freq = fast_expf(-LOG10000 * (float)i / 32.0f);
        float sv, cv;
        fast_sincosf(t * 1000.0f * freq, &sv, &cv);
        tf[i] = sv;
        tf[32 + i] = cv;
    }
    for (int32_t o = 0; o < C_EMB; o++) {
        const float *wo = M.t_fc1_w + o * 64;
        float acc = M.t_fc1_b[o];
        for (int32_t i = 0; i < 64; i++) acc += wo[i] * tf[i];
        h1[o] = silu_f(acc);
    }
    if (cls_id < 0 || cls_id >= NUM_CLS) cls_id = 10;
    const float *ce = M.cls_emb + cls_id * C_EMB;
    for (int32_t o = 0; o < C_EMB; o++) {
        const float *wo = M.t_fc2_w + o * C_EMB;
        float acc = M.t_fc2_b[o] + ce[o];
        for (int32_t i = 0; i < C_EMB; i++) acc += wo[i] * h1[i];
        e[o] = silu_f(acc);
    }

    /* 2) Stem + Factorized 2D PosEmb -> act_a [C0, 16, 16] */
    conv3x3_fp(x_haar, M.stem_w, M.stem_b, act_a, 12, C0, 16, 16);
    for (int32_t c = 0; c < C0; c++) {
        const float *py = M.pos_y + c * 16;
        const float *px = M.pos_x + c * 16;
        float *ac = act_a + c * 256;
        for (int32_t y = 0; y < 16; y++) {
            float vy = py[y];
            for (int32_t x_ = 0; x_ < 16; x_++) ac[y * 16 + x_] += vy + px[x_];
        }
    }

    /* 3) Encoder 0 (16x16, C0=64) */
    for (int i = 0; i < N0; i++) run_block(&M.enc0[i], act_a, e, t, 16, 16);
    for (int32_t i = 0; i < C0 * 256; i++) skip0_buf[i] = act_a[i];

    /* 4) Down0: Haar(16->8) -> act_b [4*C0, 64] -> TLin -> act_a [C1, 64] */
    haar2d_fwd_c(act_a, act_b, C0, 16, 16);
    tlin_1x1(&M.down0, act_b, act_a, 64, 0);
    for (int i = 0; i < N1; i++) run_block(&M.enc1[i], act_a, e, t, 8, 8);
    for (int32_t i = 0; i < C1 * 64; i++) skip1_buf[i] = act_a[i];

    /* 5) Down1: Haar(8->4) -> act_b [4*C1, 16] -> TLin -> act_a [C2, 16] */
    haar2d_fwd_c(act_a, act_b, C1, 8, 8);
    tlin_1x1(&M.down1, act_b, act_a, 16, 0);
    for (int i = 0; i < N2; i++) run_block(&M.mid[i], act_a, e, t, 4, 4);

    /* 6) Up1: TLin -> act_b [4*C1, 16] -> InvHaar(4->8) -> act_a [C1, 64] + skip1 */
    tlin_1x1(&M.up1, act_a, act_b, 16, 0);
    haar2d_inv_c(act_b, act_a, C1, 4, 4);
    for (int32_t c = 0; c < C1; c++) {
        float g = M.skip_gate1[c];
        float *ac = act_a + c * 64;
        const float *sc = skip1_buf + c * 64;
        for (int32_t s = 0; s < 64; s++) ac[s] += g * sc[s];
    }
    for (int i = 0; i < N1; i++) run_block(&M.dec1[i], act_a, e, t, 8, 8);

    /* 7) Up0: TLin -> act_b [4*C0, 64] -> InvHaar(8->16) -> act_a [C0, 256] + skip0 */
    tlin_1x1(&M.up0, act_a, act_b, 64, 0);
    haar2d_inv_c(act_b, act_a, C0, 8, 8);
    for (int32_t c = 0; c < C0; c++) {
        float g = M.skip_gate0[c];
        float *ac = act_a + c * 256;
        const float *sc = skip0_buf + c * 256;
        for (int32_t s = 0; s < 256; s++) ac[s] += g * sc[s];
    }
    for (int i = 0; i < N0; i++) run_block(&M.dec0[i], act_a, e, t, 16, 16);

    /* 8) Head: RMSNorm + SiLU + Conv3x3 -> v_out [12, 16, 16] */
    rmsnorm2d(act_a, M.head_norm, act_b, C0, 256);
    for (int32_t i = 0; i < C0 * 256; i++) act_b[i] = silu_f(act_b[i]);
    conv3x3_fp(act_b, M.head_w, M.head_b, v_out, C0, 12, 16, 16);
}

static void pred_v_cfg(const float *x, float t, int32_t cls_id, float cfg, float *v_out, int32_t *nfe_cnt) {
    if (fabsf_c(cfg - 1.0f) < 1e-4f || cls_id == 10) {
        forward_velocity(x, t, cls_id, v_out);
        (*nfe_cnt) += 1;
    } else {
        forward_velocity(x, t, cls_id, v_out);
        forward_velocity(x, t, 10, io_vel);
        for (int32_t i = 0; i < 3072; i++) {
            v_out[i] = io_vel[i] + cfg * (v_out[i] - io_vel[i]);
        }
        (*nfe_cnt) += 2;
    }
}

static void rgb_to_rgba_out(void) {
    for (int32_t y = 0; y < 32; y++) {
        for (int32_t x = 0; x < 32; x++) {
            int32_t p = y * 32 + x;
            for (int32_t ch = 0; ch < 3; ch++) {
                float v = io_out_rgb[ch * 1024 + p];
                if (v < -1.0f) v = -1.0f;
                if (v > 1.0f) v = 1.0f;
                int32_t q = (int32_t)((v + 1.0f) * 127.5f + 0.5f);
                if (q < 0) q = 0;
                if (q > 255) q = 255;
                io_out_rgba[p * 4 + ch] = (uint8_t)q;
            }
            io_out_rgba[p * 4 + 3] = 255u;
        }
    }
}

/* ---------------- Public WASM Generation & Editing APIs ---------------- */
WASM_EXPORT int32_t generate_image(int32_t cls_id, int32_t steps, int32_t use_heun, float cfg, uint32_t seed) {
    if (!model_ready || steps < 1 || steps > 64) return -1;
    max_so4_drift = 0.0f;
    rng_seed(seed);
    fill_randn(io_x_h, 3072);
    int32_t nfe = 0;
    float dt = 1.0f / (float)steps;
    for (int32_t i = 0; i < steps; i++) {
        float t0 = 1.0f - (float)i * dt;
        float t1 = 1.0f - (float)(i + 1) * dt;
        if (t1 < 0.0f) t1 = 0.0f;
        pred_v_cfg(io_x_h, t0, cls_id, cfg, io_v0, &nfe);
        if (use_heun && i < steps - 1) {
            for (int32_t k = 0; k < 3072; k++) io_xtmp[k] = io_x_h[k] - dt * io_v0[k];
            pred_v_cfg(io_xtmp, t1, cls_id, cfg, io_v1, &nfe);
            for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= 0.5f * dt * (io_v0[k] + io_v1[k]);
        } else {
            for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= dt * io_v0[k];
        }
    }
    haar2d_inv_c(io_x_h, io_out_rgb, 3, 16, 16);
    rgb_to_rgba_out();
    telemetry[4] = max_so4_drift;
    telemetry[5] = (float)nfe;
    return nfe;
}

WASM_EXPORT int32_t inpaint_image(int32_t cls_id, int32_t steps, float cfg, uint32_t seed) {
    if (!model_ready || steps < 1 || steps > 64) return -1;
    max_so4_drift = 0.0f;
    haar2d_fwd_c(io_input_rgb, io_x0_h, 3, 32, 32);
    rng_seed(seed);
    fill_randn(io_z_h, 3072);
    for (int32_t k = 0; k < 3072; k++) io_x_h[k] = io_z_h[k];

    /* Downsample 32x32 mask to 16x16 Haar block mask (max pool 2x2) */
    float m_h[256];
    for (int32_t y = 0; y < 16; y++) {
        for (int32_t x = 0; x < 16; x++) {
            float m = io_mask[(2*y)*32 + (2*x)];
            float m1 = io_mask[(2*y)*32 + (2*x+1)];
            float m2 = io_mask[(2*y+1)*32 + (2*x)];
            float m3 = io_mask[(2*y+1)*32 + (2*x+1)];
            if (m1 > m) m = m1;
            if (m2 > m) m = m2;
            if (m3 > m) m = m3;
            m_h[y * 16 + x] = m;
        }
    }

    int32_t nfe = 0;
    float dt = 1.0f / (float)steps;
    for (int32_t i = 0; i < steps; i++) {
        float t0 = 1.0f - (float)i * dt;
        for (int32_t ch = 0; ch < 12; ch++) {
            for (int32_t s = 0; s < 256; s++) {
                int32_t idx = ch * 256 + s;
                float m = m_h[s];
                float known_t = (1.0f - t0) * io_x0_h[idx] + t0 * io_z_h[idx];
                io_x_h[idx] = m * io_x_h[idx] + (1.0f - m) * known_t;
            }
        }
        pred_v_cfg(io_x_h, t0, cls_id, cfg, io_v0, &nfe);
        for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= dt * io_v0[k];
    }
    haar2d_inv_c(io_x_h, io_out_rgb, 3, 16, 16);
    /* Exact pixel blend outside mask */
    for (int32_t ch = 0; ch < 3; ch++) {
        for (int32_t p = 0; p < 1024; p++) {
            float m = io_mask[p];
            io_out_rgb[ch * 1024 + p] = m * io_out_rgb[ch * 1024 + p] + (1.0f - m) * io_input_rgb[ch * 1024 + p];
        }
    }
    rgb_to_rgba_out();
    telemetry[4] = max_so4_drift;
    telemetry[5] = (float)nfe;
    return nfe;
}

WASM_EXPORT int32_t edit_invert_and_steer(int32_t src_cls, int32_t dst_cls, float t_edit, int32_t steps, float cfg) {
    if (!model_ready || steps < 1 || steps > 32) return -1;
    if (t_edit < 0.05f) t_edit = 0.05f;
    if (t_edit > 0.95f) t_edit = 0.95f;
    max_so4_drift = 0.0f;
    haar2d_fwd_c(io_input_rgb, io_x_h, 3, 32, 32);
    int32_t nfe = 0;
    float dt = t_edit / (float)steps;

    /* 1) Backward Midpoint ODE Inversion: t = 0 -> t_edit */
    for (int32_t i = 0; i < steps; i++) {
        float t0 = (float)i * dt;
        float t_mid = t0 + 0.5f * dt;
        forward_velocity(io_x_h, t0, src_cls, io_v0); nfe++;
        for (int32_t k = 0; k < 3072; k++) io_xtmp[k] = io_x_h[k] + 0.5f * dt * io_v0[k];
        forward_velocity(io_xtmp, t_mid, src_cls, io_v1); nfe++;
        for (int32_t k = 0; k < 3072; k++) io_x_h[k] += dt * io_v1[k];
    }

    /* 2) Forward Guided Re-Integration: t = t_edit -> 0 */
    for (int32_t i = 0; i < steps; i++) {
        float t0 = t_edit - (float)i * dt;
        if (src_cls == dst_cls && fabsf_c(cfg - 1.0f) < 1e-4f) {
            float t_mid = t0 - 0.5f * dt;
            forward_velocity(io_x_h, t0, dst_cls, io_v0); nfe++;
            for (int32_t k = 0; k < 3072; k++) io_xtmp[k] = io_x_h[k] - 0.5f * dt * io_v0[k];
            forward_velocity(io_xtmp, t_mid, dst_cls, io_v1); nfe++;
            for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= dt * io_v1[k];
        } else {
            pred_v_cfg(io_x_h, t0, dst_cls, cfg, io_v0, &nfe);
            for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= dt * io_v0[k];
        }
    }
    haar2d_inv_c(io_x_h, io_out_rgb, 3, 16, 16);
    rgb_to_rgba_out();
    telemetry[4] = max_so4_drift;
    telemetry[5] = (float)nfe;
    return nfe;
}

WASM_EXPORT int32_t sketch_to_image(int32_t cls_id, float strength, int32_t steps, float cfg, uint32_t seed) {
    if (!model_ready || steps < 1 || steps > 64) return -1;
    if (strength < 0.05f) strength = 0.05f;
    if (strength > 1.0f) strength = 1.0f;
    max_so4_drift = 0.0f;
    haar2d_fwd_c(io_input_rgb, io_x0_h, 3, 32, 32);
    rng_seed(seed);
    fill_randn(io_z_h, 3072);
    for (int32_t k = 0; k < 3072; k++) {
        io_x_h[k] = (1.0f - strength) * io_x0_h[k] + strength * io_z_h[k];
    }
    int32_t nfe = 0;
    float dt = strength / (float)steps;
    for (int32_t i = 0; i < steps; i++) {
        float t0 = strength - (float)i * dt;
        pred_v_cfg(io_x_h, t0, cls_id, cfg, io_v0, &nfe);
        for (int32_t k = 0; k < 3072; k++) io_x_h[k] -= dt * io_v0[k];
    }
    haar2d_inv_c(io_x_h, io_out_rgb, 3, 16, 16);
    rgb_to_rgba_out();
    telemetry[4] = max_so4_drift;
    telemetry[5] = (float)nfe;
    return nfe;
}

WASM_EXPORT int32_t run_golden_test(void) {
    if (!model_ready) return -1;
    max_so4_drift = 0.0f;
    for (int32_t i = 0; i < 3072; i++) {
        float s, c;
        fast_sincosf((float)i * 0.137f + 0.25f, &s, &c);
        io_x_h[i] = s;
    }
    forward_velocity(io_x_h, 0.5f, 1, io_vel);
    telemetry[4] = max_so4_drift;
    telemetry[5] = 1.0f;
    return 0;
}

/* ---------------- Buffer Pointer Exports ---------------- */
WASM_EXPORT uint8_t *get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float   *get_input_rgb_ptr(void) { return io_input_rgb; }
WASM_EXPORT float   *get_mask_ptr(void)      { return io_mask; }
WASM_EXPORT float   *get_out_rgb_ptr(void)   { return io_out_rgb; }
WASM_EXPORT uint8_t *get_out_rgba_ptr(void)  { return io_out_rgba; }
WASM_EXPORT float   *get_vel_ptr(void)       { return io_vel; }
WASM_EXPORT float   *get_telemetry_ptr(void) { return telemetry; }
