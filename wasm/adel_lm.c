/*
 * Adel-Shi v4 (ADL2) — Freestanding C99 -> wasm32 Engine (ZERO libc, ZERO JS imports!)
 * Multi-Size & Dynamic-Vocab 1.58-bit Prosody-Aware Linear-Time O(L) Chinese Classical Poetry LM
 *   - Supports ANY ADL2 scaling tier & vocabulary (V <= 8192, D <= 320, L <= 8) in one binary:
 *       nano   (3L, D=100, SO(5)^20,  4.0 KiB O(1) state)
 *       base   (4L, D=140, SO(5)^28,  7.1 KiB O(1) state)
 *       medium (6L, D=220, SO(5)^44, 16.3 KiB O(1) state)
 *       large  (8L, D=320, SO(5)^64, 31.3 KiB O(1) state)
 *   - Supports V = 8,192 (45 prosody tags + 8,147 CJK chars: 100% GB2312 + full Tang/Song classics)
 *     as well as legacy V = 3,072 binaries.
 *   - Persistent Theme & Full Opening-Line Anchor (W_top, body_cjk < 7) across all layers
 *   - Built-in Exact Prosody-Guided Neural Beam Search (五绝/七绝/五律/七律):
 *       * mode 0: 起句续写 (Opening Prompt)
 *       * mode 1: 命题作诗 (Theme/Title)
 *       * mode 2: 藏头诗   (Acrostic — theme-anchored, future-head reserved, strict 格律/双押/零重字)
 *       * mode 3: 回文诗   (Reversible Palindrome — bidirectional neural beam search + dual Ping-Ze/rhyme!)
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define V_MAX           8192
#define D_MAX           320
#define L_MAX           8
#define NB_MAX          64
#define K_REFL          2
#define K_CONV          3
#define ANCHOR_BODY_CJK 7

#define TOK_BOS   0
#define TOK_EOS   1
#define TOK_NL    2
#define TOK_COMMA 3
#define TOK_DOT   4
#define TOK_SEP   44
#define CJK_START 45

#define MAX_BEAM      8
#define MAX_OUT       84
#define MODEL_BUF_CAP 3145728

static inline float fabsf_c(float x) { return x < 0.0f ? -x : x; }
static inline float fast_sqrtf(float x) { return (x <= 0.0f) ? 0.0f : __builtin_sqrtf(x); }

/* Accurate IEEE-754 expf via range reduction (max rel err < 3e-7) */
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
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
}

/* Accurate natural logf for log-softmax & Gumbel */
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

static inline float fast_sigmoidf(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + fast_expf(-x));
}

static inline float fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e2 = fast_expf(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

/* Raw input buffer & dynamic-size unpacked weights */
static uint8_t model_buf[MODEL_BUF_CAP];
static int32_t model_ready = 0;
static int32_t cur_v  = 3072;
static int32_t cur_d  = 140;
static int32_t cur_nl = 4;
static int32_t cur_nb = 28;

static float  e_scale = 0.0f, sc_in = 1.0f, sc_out = 1.0f;
static int8_t E_tok_q[V_MAX * D_MAX];
static int8_t L_q[L_MAX][7][D_MAX * D_MAX];
static float  L_scales[L_MAX][7];
static float  L_dw_w[L_MAX][K_CONV * D_MAX];
static float  L_dw_b[L_MAX][D_MAX];
static float  L_g1[L_MAX][D_MAX];
static float  L_g2[L_MAX][D_MAX];
static float  L_b[L_MAX][6][D_MAX];
static float  L_alpha[L_MAX][D_MAX];
static float  L_Vrefl[L_MAX][NB_MAX * K_REFL * 5];
static float  g_f[D_MAX];
static float  b_out[V_MAX];
static uint8_t vocab_utf8[V_MAX * 3];
static uint8_t phono[V_MAX * 2];

typedef struct {
    float h_state[L_MAX][D_MAX];
    float conv_buf[L_MAX][2][D_MAX];
    float anchor_sum[D_MAX];
    int32_t anchor_cnt;
    int32_t in_body;
    int32_t body_cjk;
} InferState;

static InferState main_st;
static float   logits_buf[V_MAX];
static float   work_logits[V_MAX];
static int32_t top5_ids[5];
static float   top5_probs[5];
static float   telemetry[16];
static int32_t step_count = 0;
static uint32_t prng_s = 133791827u;

static int32_t recent_toks[32];
static int32_t recent_len = 0;

/* Beam-search buffers */
static uint16_t prompt_buf[32];
static uint16_t composed_toks[MAX_OUT];
static int32_t  audit_info[16];

typedef struct {
    InferState st;
    float      pure_score;
    float      fwd_score;
    float      rank_score;
    uint16_t   toks[MAX_OUT];
    uint16_t   used[64];
    int16_t    len;
    int16_t    n_used;
    uint8_t    season_mask;
    uint8_t    target_xinyun;
    uint8_t    rev_target_xinyun;
    uint8_t    s0_strict_ze;
    uint8_t    active;
} Beam;

static Beam beams_a[MAX_BEAM];
static Beam beams_b[MAX_BEAM];
static float beam_logits[MAX_BEAM][V_MAX];

static inline uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline float read_f32(const uint8_t *p) {
    union { uint32_t u; float f; } v;
    v.u = read_u32(p);
    return v.f;
}

static void zero_mem(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) p[i] = 0;
}

static void copy_mem(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

static size_t unpack_trits(const uint8_t *src, int8_t *dst, size_t n) {
    size_t bi = 0;
    for (size_t i = 0; i < n; i += 5) {
        uint8_t b = src[bi++];
        for (size_t k = 0; k < 5 && i + k < n; k++) {
            dst[i + k] = (int8_t)((b % 3) - 1);
            b /= 3;
        }
    }
    return bi;
}

WASM_EXPORT uint8_t  *get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT int32_t   get_model_buf_cap(void) { return MODEL_BUF_CAP; }
WASM_EXPORT int32_t   get_v_size(void)        { return cur_v; }
WASM_EXPORT int32_t   get_d_model(void)       { return cur_d; }
WASM_EXPORT int32_t   get_n_layers(void)      { return cur_nl; }
WASM_EXPORT uint8_t  *get_vocab_ptr(void)     { return vocab_utf8; }
WASM_EXPORT uint8_t  *get_phono_ptr(void)     { return phono; }
WASM_EXPORT float    *get_logits_ptr(void)    { return logits_buf; }
WASM_EXPORT int32_t  *get_top5_ids_ptr(void)  { return top5_ids; }
WASM_EXPORT float    *get_top5_probs_ptr(void){ return top5_probs; }
WASM_EXPORT float    *get_state_ptr(void)     { return &main_st.h_state[0][0]; }
WASM_EXPORT float    *get_telemetry_ptr(void) { return telemetry; }
WASM_EXPORT uint16_t *get_prompt_buf_ptr(void){ return prompt_buf; }
WASM_EXPORT uint16_t *get_composed_ptr(void)  { return composed_toks; }
WASM_EXPORT int32_t  *get_audit_ptr(void)     { return audit_info; }

static inline int32_t state_bytes_const(void) {
    return (3 * cur_nl + 1) * cur_d * 4;
}
WASM_EXPORT int32_t get_state_bytes(void) { return state_bytes_const(); }

WASM_EXPORT void reset_state(void) {
    zero_mem(&main_st, sizeof(main_st));
    step_count = 0;
    recent_len = 0;
    for (int i = 0; i < 16; i++) telemetry[i] = 0.0f;
    telemetry[5] = (float)state_bytes_const();
}

WASM_EXPORT int32_t init_model(int32_t byte_len) {
    if (byte_len < 32 || byte_len > MODEL_BUF_CAP) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' || model_buf[2] != 'L' || model_buf[3] != '2') return -2;

    uint16_t v  = read_u16(model_buf + 4);
    uint16_t d  = read_u16(model_buf + 6);
    uint16_t nl = read_u16(model_buf + 8);
    uint16_t nb = read_u16(model_buf + 10);
    if (v < 256 || v > V_MAX || d < 20 || d > D_MAX || (d % 20) != 0 || nl < 1 || nl > L_MAX || nb != d / 5) return -3;

    cur_v  = (int32_t)v;
    cur_d  = (int32_t)d;
    cur_nl = (int32_t)nl;
    cur_nb = (int32_t)nb;

    e_scale = read_f32(model_buf + 12);
    sc_in   = read_f32(model_buf + 16);
    sc_out  = read_f32(model_buf + 20);
    float bo_scale = read_f32(model_buf + 24);

    size_t off = 32;
    off += unpack_trits(model_buf + off, E_tok_q, (size_t)cur_v * (size_t)cur_d);
    for (int l = 0; l < cur_nl; l++)
        for (int m = 0; m < 7; m++)
            off += unpack_trits(model_buf + off, L_q[l][m], (size_t)cur_d * (size_t)cur_d);

    for (int l = 0; l < cur_nl; l++) {
        for (int m = 0; m < 7; m++) { L_scales[l][m] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < K_CONV * cur_d; i++) { L_dw_w[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < cur_d; i++) { L_dw_b[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < cur_d; i++) { L_g1[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < cur_d; i++) { L_g2[l][i] = read_f32(model_buf + off); off += 4; }
        for (int m = 0; m < 6; m++)
            for (int i = 0; i < cur_d; i++) { L_b[l][m][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < cur_d; i++) { L_alpha[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < cur_nb * K_REFL * 5; i++) { L_Vrefl[l][i] = read_f32(model_buf + off); off += 4; }
    }

    for (int i = 0; i < cur_d; i++) { g_f[i] = read_f32(model_buf + off); off += 4; }
    for (int i = 0; i < cur_v; i++) {
        int16_t bq = (int16_t)read_u16(model_buf + off);
        off += 2;
        b_out[i] = (float)bq * bo_scale;
    }
    if (off + (size_t)cur_v * 3 <= (size_t)byte_len) {
        for (size_t i = 0; i < (size_t)cur_v * 3; i++) vocab_utf8[i] = model_buf[off + i];
        off += (size_t)cur_v * 3;
    }
    if (off + (size_t)cur_v * 2 <= (size_t)byte_len) {
        for (size_t i = 0; i < (size_t)cur_v * 2; i++) phono[i] = model_buf[off + i];
    }

    model_ready = 1;
    reset_state();
    return 0;
}

static inline void rmsnorm_d(const float *x, const float *g, float *y) {
    const int D = cur_d;
    float s2 = 0.0f;
    for (int d = 0; d < D; d++) s2 += x[d] * x[d];
    float inv = 1.0f / fast_sqrtf(s2 * (1.0f / (float)D) + 1e-5f);
    if (g) {
        for (int d = 0; d < D; d++) y[d] = x[d] * inv * g[d];
    } else {
        for (int d = 0; d < D; d++) y[d] = x[d] * inv;
    }
}

static inline void tmat_vec_d(const int8_t *q, float scale, const float *x, const float *b, float *y) {
    const int D = cur_d;
    for (int r = 0; r < D; r++) {
        const int8_t *qr = q + r * D;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int c = 0; c < D; c += 4) {
            a0 += (float)qr[c + 0] * x[c + 0];
            a1 += (float)qr[c + 1] * x[c + 1];
            a2 += (float)qr[c + 2] * x[c + 2];
            a3 += (float)qr[c + 3] * x[c + 3];
        }
        y[r] = (a0 + a1 + a2 + a3) * scale + (b ? b[r] : 0.0f);
    }
}

static float so5_apply(const float *in, const float *V, float *out) {
    const int NB = cur_nb;
    float max_iso_err = 0.0f;
    for (int b = 0; b < NB; b++) {
        const float *xb = in + b * 5;
        float *ob = out + b * 5;
        const float *v0 = V + (b * 2 + 0) * 5;
        const float *v1 = V + (b * 2 + 1) * 5;

        float norm_in2 = 0.0f, n0 = 1e-6f, d0 = 0.0f;
        for (int i = 0; i < 5; i++) {
            norm_in2 += xb[i] * xb[i];
            n0 += v0[i] * v0[i];
            d0 += xb[i] * v0[i];
        }
        float c0 = 2.0f * d0 / n0;
        float mb[5];
        for (int i = 0; i < 5; i++) mb[i] = xb[i] - c0 * v0[i];

        float n1 = 1e-6f, d1 = 0.0f;
        for (int i = 0; i < 5; i++) { n1 += v1[i] * v1[i]; d1 += mb[i] * v1[i]; }
        float c1 = 2.0f * d1 / n1;
        float norm_out2 = 0.0f;
        for (int i = 0; i < 5; i++) {
            ob[i] = mb[i] - c1 * v1[i];
            norm_out2 += ob[i] * ob[i];
        }
        float err = fabsf_c(fast_sqrtf(norm_out2) - fast_sqrtf(norm_in2));
        if (err > max_iso_err) max_iso_err = err;
    }
    return max_iso_err;
}

static int32_t step_state_internal(InferState *st, int32_t tok, float *out_logits, float *max_iso_out, float *layer_norms_out) {
    const int D = cur_d;
    const int NL = cur_nl;
    float x[D_MAX], xn[D_MAX], xc[D_MAX], u[D_MAX], tb[D_MAX], gp[D_MAX];
    float r_out[D_MAX], ro[D_MAX], fu[D_MAX], fv[D_MAX], ff[D_MAX], fo[D_MAX];
    float topic_v[D_MAX];

    const int8_t *er = E_tok_q + (size_t)tok * (size_t)D;
    if (tok == TOK_BOS) {
        zero_mem(st->anchor_sum, (size_t)D * sizeof(float));
        st->anchor_cnt = 0; st->in_body = 0; st->body_cjk = 0;
    } else if (tok == TOK_SEP) {
        st->in_body = 1;
    } else if (tok != TOK_EOS) {
        int add = 0;
        if (!st->in_body) add = 1;
        else if (st->body_cjk < ANCHOR_BODY_CJK && tok >= CJK_START) { add = 1; st->body_cjk++; }
        if (add) {
            for (int d = 0; d < D; d++) st->anchor_sum[d] += (float)er[d];
            st->anchor_cnt++;
        }
    }
    if (st->anchor_cnt > 0) {
        float inv_c = 1.0f / (float)st->anchor_cnt;
        float mv[D_MAX];
        for (int d = 0; d < D; d++) mv[d] = st->anchor_sum[d] * inv_c;
        rmsnorm_d(mv, NULL, topic_v);
    } else {
        zero_mem(topic_v, (size_t)D * sizeof(float));
    }

    const float mult_in = sc_in * e_scale;
    for (int d = 0; d < D; d++) x[d] = (float)er[d] * mult_in;

    float max_iso = 0.0f;
    for (int l = 0; l < NL; l++) {
        rmsnorm_d(x, L_g1[l], xn);

        const float *dw0 = L_dw_w[l] + 0 * D;
        const float *dw1 = L_dw_w[l] + 1 * D;
        const float *dw2 = L_dw_w[l] + 2 * D;
        const float *dwb = L_dw_b[l];
        for (int d = 0; d < D; d++) {
            xc[d] = dw0[d] * xn[d] + dw1[d] * st->conv_buf[l][0][d] + dw2[d] * st->conv_buf[l][1][d] + dwb[d];
            st->conv_buf[l][1][d] = st->conv_buf[l][0][d];
            st->conv_buf[l][0][d] = xn[d];
        }

        tmat_vec_d(L_q[l][0], L_scales[l][0], xc, L_b[l][0], u);
        tmat_vec_d(L_q[l][3], L_scales[l][3], topic_v, NULL, tb);
        tmat_vec_d(L_q[l][1], L_scales[l][1], xc, L_b[l][1], gp);

        float iso = so5_apply(st->h_state[l], L_Vrefl[l], r_out);
        if (iso > max_iso) max_iso = iso;

        float h_n2 = 0.0f;
        for (int d = 0; d < D; d++) {
            float gs = fast_sigmoidf(gp[d]);
            float hv = L_alpha[l][d] * r_out[d] + gs * (u[d] + tb[d]);
            st->h_state[l][d] = hv;
            h_n2 += hv * hv;
        }
        if (layer_norms_out) layer_norms_out[l] = fast_sqrtf(h_n2);

        tmat_vec_d(L_q[l][2], L_scales[l][2], st->h_state[l], L_b[l][2], ro);
        for (int d = 0; d < D; d++) x[d] += ro[d];

        rmsnorm_d(x, L_g2[l], xn);
        tmat_vec_d(L_q[l][4], L_scales[l][4], xn, L_b[l][3], fu);
        tmat_vec_d(L_q[l][5], L_scales[l][5], xn, L_b[l][4], fv);
        for (int d = 0; d < D; d++) {
            float uv = fu[d];
            ff[d] = (uv * fast_sigmoidf(uv)) * fast_tanhf(fv[d]);
        }
        tmat_vec_d(L_q[l][6], L_scales[l][6], ff, L_b[l][5], fo);
        for (int d = 0; d < D; d++) x[d] += fo[d];
    }

    rmsnorm_d(x, g_f, xn);
    const float mult_out = sc_out * e_scale;
    int32_t best_id = 1;
    float best_v = -1e30f;
    for (int v = 0; v < cur_v; v++) {
        const int8_t *ev = E_tok_q + (size_t)v * (size_t)D;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int d = 0; d < D; d += 4) {
            a0 += (float)ev[d + 0] * xn[d + 0];
            a1 += (float)ev[d + 1] * xn[d + 1];
            a2 += (float)ev[d + 2] * xn[d + 2];
            a3 += (float)ev[d + 3] * xn[d + 3];
        }
        float lg = (a0 + a1 + a2 + a3) * mult_out + b_out[v];
        out_logits[v] = lg;
        if (v >= CJK_START && lg > best_v) { best_v = lg; best_id = v; }
    }
    if (max_iso_out) *max_iso_out = max_iso;
    return best_id;
}

WASM_EXPORT int32_t step_token(int32_t tok) {
    if (!model_ready || tok < 0 || tok >= cur_v) return -1;
    float max_iso = 0.0f;
    float ln[L_MAX];
    for (int i = 0; i < L_MAX; i++) ln[i] = 0.0f;
    int32_t best_id = step_state_internal(&main_st, tok, logits_buf, &max_iso, ln);
    step_count++;
    if (tok >= CJK_START) {
        recent_toks[recent_len & 31] = tok;
        recent_len++;
    }
    telemetry[0] = (float)step_count;
    telemetry[1] = ln[0]; telemetry[2] = ln[1]; telemetry[3] = ln[2];
    telemetry[4] = max_iso;
    telemetry[5] = (float)state_bytes_const();
    telemetry[8] = ln[3];
    return best_id;
}

static inline float randu_w(void) {
    uint32_t x = prng_s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    prng_s = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

static inline float rand_gumbel(void) {
    float u = randu_w();
    if (u < 1e-6f) u = 1e-6f;
    if (u > 0.999999f) u = 0.999999f;
    return -fast_logf(-fast_logf(u));
}

WASM_EXPORT void compute_top5_hud(float temp) {
    if (temp < 0.05f) temp = 0.05f;
    int32_t tk_id[5] = {-1, -1, -1, -1, -1};
    float   tk_val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    float mx = -1e30f;
    for (int v = 1; v < cur_v; v++) {
        if (v >= 5 && v <= 44) continue;
        if (logits_buf[v] > mx) mx = logits_buf[v];
    }
    float full_sum = 0.0f;
    for (int v = 1; v < cur_v; v++) {
        if (v >= 5 && v <= 44) continue;
        float val = logits_buf[v];
        full_sum += fast_expf((val - mx) / temp);
        if (val > tk_val[4]) {
            int j = 4;
            while (j > 0 && val > tk_val[j - 1]) {
                tk_val[j] = tk_val[j - 1]; tk_id[j] = tk_id[j - 1]; j--;
            }
            tk_val[j] = val; tk_id[j] = v;
        }
    }
    for (int k = 0; k < 5; k++) {
        top5_ids[k] = tk_id[k];
        top5_probs[k] = (tk_id[k] >= 0) ? (fast_expf((tk_val[k] - mx) / temp) / (full_sum + 1e-9f)) : 0.0f;
    }
    telemetry[7] = top5_probs[0];
}

WASM_EXPORT int32_t sample_next(float temp, int32_t top_k, float rep_penalty, uint32_t seed) {
    if (seed != 0u) prng_s = seed;
    if (temp < 0.05f) temp = 0.05f;
    if (top_k < 1) top_k = 1;
    if (top_k > 32) top_k = 32;

    float mx = -1e30f;
    int n_rec = recent_len < 32 ? recent_len : 32;
    for (int v = 0; v < cur_v; v++) {
        float lg = logits_buf[v];
        if (v == 0 || (v >= 5 && v <= 44)) lg = -1e20f;
        if (rep_penalty > 1.0f && v >= CJK_START) {
            for (int r = 0; r < n_rec; r++) {
                if (recent_toks[r] == v) {
                    lg = (lg > 0.0f) ? (lg / rep_penalty) : (lg * rep_penalty);
                    break;
                }
            }
        }
        work_logits[v] = lg;
        if (lg > mx) mx = lg;
    }

    int32_t tk_id[32];
    float   tk_val[32];
    for (int k = 0; k < top_k; k++) { tk_id[k] = 1; tk_val[k] = -1e30f; }
    float full_sum = 0.0f;
    for (int v = 1; v < cur_v; v++) {
        if (v >= 5 && v <= 44) continue;
        float val = work_logits[v];
        full_sum += fast_expf((val - mx) / temp);
        if (val > tk_val[top_k - 1]) {
            int j = top_k - 1;
            while (j > 0 && val > tk_val[j - 1]) {
                tk_val[j] = tk_val[j - 1]; tk_id[j] = tk_id[j - 1]; j--;
            }
            tk_val[j] = val; tk_id[j] = v;
        }
    }
    float sub_sum = 0.0f, p_sub[32];
    for (int k = 0; k < top_k; k++) {
        p_sub[k] = fast_expf((tk_val[k] - tk_val[0]) / temp);
        sub_sum += p_sub[k];
    }
    for (int k = 0; k < 5; k++) {
        if (k < top_k) {
            top5_ids[k] = tk_id[k];
            top5_probs[k] = fast_expf((tk_val[k] - mx) / temp) / (full_sum + 1e-9f);
        } else {
            top5_ids[k] = -1; top5_probs[k] = 0.0f;
        }
    }
    telemetry[7] = top5_probs[0];

    float r = randu_w() * sub_sum, acc = 0.0f;
    for (int k = 0; k < top_k; k++) {
        acc += p_sub[k];
        if (r <= acc) return tk_id[k];
    }
    return tk_id[0];
}

/* ============================================================================
 * EXACT PROSODY-GUIDED NEURAL BEAM SEARCH (格律 · 平水韵 · 中华新韵 · 零重字 · 藏头诗)
 * ============================================================================ */

static inline int ph_can_ping(int v)  { return (phono[v * 2] & 1) != 0; }
static inline int ph_can_ze(int v)    { return (phono[v * 2] & 2) != 0; }
static inline int ph_pure(int v)      { return (phono[v * 2] & 4) != 0; }
static inline int ph_rhyme_ok(int v)  { return (phono[v * 2] & 8) != 0; }
static inline int ph_xinyun(int v)    { return (phono[v * 2] >> 4) & 15; }
static inline int ph_rhyme_id(int v)  { return phono[v * 2 + 1] & 31; }
static inline int ph_season(int v)    { return (phono[v * 2 + 1] >> 5) & 7; }

static const uint8_t PAT_TABLE[4][8] = {
    {0, 1, 2, 3, 0, 1, 2, 3},
    {3, 1, 2, 3, 0, 1, 2, 3},
    {2, 3, 0, 1, 2, 3, 0, 1},
    {1, 3, 0, 1, 2, 3, 0, 1},
};

static int req_tone_at(int line_len, int ltype, int col, int s0_strict_ze) {
    if (line_len == 7) {
        if (col == 0) return 0;
        if (col == 1) return (ltype == 0 || ltype == 3) ? 1 : 2;
        col -= 2;
    }
    if (ltype == 0) {
        if (col == 1 || col == 4) return 2;
        if (col == 2 || col == 3) return 1;
        return 0;
    }
    if (ltype == 1) {
        if (col == 1 || col == 4) return 1;
        if (col == 3) return 2;
        if (col == 2) return s0_strict_ze ? 1 : 0;
        return 0;
    }
    if (ltype == 2) {
        if (col == 1 || col == 2) return 1;
        if (col == 3 || col == 4) return 2;
        return 0;
    }
    if (col == 1 || col == 2) return 2;
    if (col == 3 || col == 4) return 1;
    return 0;
}

static int prompt_matches_pat(const uint16_t *p, int plen, int line_len, int pid) {
    int ltype = PAT_TABLE[pid][0];
    int check_n = plen < line_len ? plen : line_len;
    int s0_ze = 0;
    int s0_idx = (line_len == 7) ? 2 : 0;
    for (int col = 0; col < check_n; col++) {
        uint16_t tk = p[col];
        if (tk < CJK_START || tk >= cur_v) continue;
        int rt = req_tone_at(line_len, ltype, col, s0_ze);
        if (rt == 1 && !ph_can_ping(tk)) return 0;
        if (rt == 2 && !ph_can_ze(tk)) return 0;
        if (col == s0_idx) s0_ze = (!ph_can_ping(tk) && ph_can_ze(tk)) ? 1 : 0;
    }
    if (check_n == line_len && (pid == 1 || pid == 3)) {
        uint16_t end_tk = p[line_len - 1];
        if (ph_rhyme_id(end_tk) >= 30 || !ph_rhyme_ok(end_tk)) return 0;
    }
    return 1;
}

static int beam_has_used(const Beam *bm, uint16_t tk) {
    for (int i = 0; i < bm->n_used; i++) if (bm->used[i] == tk) return 1;
    return 0;
}

static void beam_record_cjk(Beam *bm, uint16_t tk) {
    if (bm->n_used < 64 && tk >= CJK_START) bm->used[bm->n_used++] = tk;
    int s = ph_season(tk);
    if (s >= 1 && s <= 4) bm->season_mask |= (uint8_t)(1u << (s - 1));
}

typedef struct {
    int16_t  beam_idx;
    uint16_t tok;
    float    pure_score;
    float    fwd_score;
    float    rank_score;
} Cand;

static InferState score_rev_st;
static float      score_rev_lg[V_MAX];
static InferState rev_pref_st_buf;
static float      rev_pref_lg_buf[V_MAX];
static InferState probe_st_buf;

static float score_rev_tokens_from_prefix(
    const InferState *pref_st, const float *pref_lg, const uint16_t *toks, int n_toks
) {
    copy_mem(&score_rev_st, pref_st, sizeof(InferState));
    copy_mem(score_rev_lg, pref_lg, (size_t)cur_v * sizeof(float));
    float tot = 0.0f;
    for (int i = 0; i < n_toks; i++) {
        uint16_t tk = toks[i];
        if (tk >= CJK_START) {
            float mx = -1e30f;
            for (int v = CJK_START; v < cur_v; v++) if (score_rev_lg[v] > mx) mx = score_rev_lg[v];
            float se = 0.0f;
            for (int v = CJK_START; v < cur_v; v++) se += fast_expf(score_rev_lg[v] - mx);
            tot += score_rev_lg[tk] - (mx + fast_logf(se + 1e-12f));
        }
        step_state_internal(&score_rev_st, tk, score_rev_lg, NULL, NULL);
    }
    return tot;
}

/*
 * mode: 0=起句续写 (prompt), 1=命题作诗 (theme), 2=藏头诗 (acrostic), 3=回文诗 (palindrome)
 */
WASM_EXPORT int32_t compose_regulated_poem(
    int32_t form_id, int32_t rhyme_pref, int32_t mode, int32_t plen,
    int32_t dual_rhyme, float temp, uint32_t seed
) {
    if (!model_ready) return -1;
    if (seed != 0u) {
        prng_s = (seed * 2654435761u) ^ 0x9e3779b9u;
        randu_w(); randu_w(); randu_w();
    }
    if (form_id < 0 || form_id > 3) form_id = 0;
    if (mode < 0 || mode > 3) mode = 0;
    if (plen < 0) plen = 0;
    if (plen > 32) plen = 32;
    if (temp < 0.1f) temp = 0.1f;
    if (temp > 1.5f) temp = 1.5f;

    const int line_len = (form_id == 0 || form_id == 2) ? 5 : 7;
    const int n_lines  = (form_id == 0 || form_id == 1) ? 4 : 8;
    const int beam_w   = (n_lines == 4) ? 8 : 6;
    const int s0_idx   = (line_len == 7) ? 2 : 0;

    uint16_t p_cjk[32];
    int n_pcjk = 0;
    for (int i = 0; i < plen; i++) {
        uint16_t tk = prompt_buf[i];
        if (tk >= CJK_START && tk < cur_v) p_cjk[n_pcjk++] = tk;
    }

    /* 1. Select compatible canonical 格律 pattern (0..3) */
    int cand_pats[4], n_cpats = 0;
    if (mode == 0 && n_pcjk > 0) {
        for (int pid = 0; pid < 4; pid++) {
            if (prompt_matches_pat(p_cjk, n_pcjk, line_len, pid)) cand_pats[n_cpats++] = pid;
        }
        if (n_cpats == 0 && n_pcjk >= 2) {
            for (int pid = 0; pid < 4; pid++) {
                int rt1 = req_tone_at(line_len, PAT_TABLE[pid][0], 1, 0);
                int ok1 = (rt1 == 1) ? ph_can_ping(p_cjk[1]) : ph_can_ze(p_cjk[1]);
                if (ok1) cand_pats[n_cpats++] = pid;
            }
        }
    }
    if (n_cpats == 0) {
        for (int pid = 0; pid < 4; pid++) cand_pats[n_cpats++] = pid;
    }

    int locked_rhyme = -1;
    int pat_id = cand_pats[0];
    if (mode == 3) {
        /* Self-dual palindrome patterns: L=7 pat 0/1/2/3 are ALL exact bidirectional Ping-Ze; prefer classic 苏轼《题金山寺》pat=1 for 7-char! */
        if (line_len == 7) pat_id = (randu_w() < 0.70f) ? 1 : 0;
        else pat_id = 0;
    } else if (mode == 0 && n_pcjk >= line_len) {
        uint16_t l0_end = p_cjk[line_len - 1];
        int r0 = ph_rhyme_id(l0_end);
        int rhyming_pats[4], n_rp = 0, nonr_pats[4], n_nrp = 0;
        for (int i = 0; i < n_cpats; i++) {
            int p = cand_pats[i];
            if (p == 1 || p == 3) rhyming_pats[n_rp++] = p;
            else nonr_pats[n_nrp++] = p;
        }
        if (n_rp > 0 && r0 < 30 && ph_rhyme_ok(l0_end) && (rhyme_pref < 0 || rhyme_pref == r0)) {
            pat_id = rhyming_pats[(int)(randu_w() * (float)n_rp) % n_rp];
            locked_rhyme = r0;
        } else if (n_nrp > 0) {
            pat_id = nonr_pats[(int)(randu_w() * (float)n_nrp) % n_nrp];
        }
    } else {
        float wsum = 0.0f, pw[4];
        for (int i = 0; i < n_cpats; i++) {
            int p = cand_pats[i];
            int is_ruyun = (p == 1 || p == 3);
            pw[i] = (line_len == 5) ? (is_ruyun ? 0.30f : 0.70f) : (is_ruyun ? 0.65f : 0.35f);
            wsum += pw[i];
        }
        float r = randu_w() * wsum, acc = 0.0f;
        pat_id = cand_pats[n_cpats - 1];
        for (int i = 0; i < n_cpats; i++) {
            acc += pw[i];
            if (r <= acc) { pat_id = cand_pats[i]; break; }
        }
    }

    /* 2. Select Pingshui Ping Rhyme Group (0..29) */
    static const uint8_t RICH_RHYMES[18] = {
        0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 21, 22, 23, 25
    };
    int rhyme_id = 0;
    if (locked_rhyme >= 0) {
        rhyme_id = locked_rhyme;
    } else if (rhyme_pref >= 0 && rhyme_pref < 30) {
        rhyme_id = rhyme_pref;
    } else {
        zero_mem(&probe_st_buf, sizeof(probe_st_buf));
        step_state_internal(&probe_st_buf, TOK_BOS, beam_logits[0], NULL, NULL);
        step_state_internal(&probe_st_buf, 5 + form_id, beam_logits[0], NULL, NULL);
        step_state_internal(&probe_st_buf, 9 + pat_id, beam_logits[0], NULL, NULL);

        float mx = -1e30f;
        for (int i = 0; i < 18; i++) {
            float lg = beam_logits[0][14 + RICH_RHYMES[i]];
            if (lg > mx) mx = lg;
        }
        float probs[18], psum = 0.0f;
        float rt = 0.75f + 0.5f * temp;
        for (int i = 0; i < 18; i++) {
            probs[i] = fast_expf((beam_logits[0][14 + RICH_RHYMES[i]] - mx) / rt);
            psum += probs[i];
        }
        float rv = randu_w() * psum, acc = 0.0f;
        rhyme_id = RICH_RHYMES[0];
        for (int i = 0; i < 18; i++) {
            acc += probs[i];
            if (rv <= acc) { rhyme_id = RICH_RHYMES[i]; break; }
        }
    }

    /* For mode==3 (回文诗), choose a rich complementary reverse Pingshui Ping rhyme group & cache reverse prefix! */
    int rev_pat = pat_id;
    int rev_rhyme = -1;
    if (mode == 3) {
        static const uint8_t PAL_REV_RHYMES[8] = {21, 0, 10, 15, 22, 3, 25, 13};
        int pick_idx = (int)(randu_w() * 8.0f) & 7;
        rev_rhyme = PAL_REV_RHYMES[pick_idx];
        if (rev_rhyme == rhyme_id) rev_rhyme = PAL_REV_RHYMES[(pick_idx + 1) & 7];
        zero_mem(&rev_pref_st_buf, sizeof(rev_pref_st_buf));
        step_state_internal(&rev_pref_st_buf, TOK_BOS, rev_pref_lg_buf, NULL, NULL);
        step_state_internal(&rev_pref_st_buf, 5 + form_id, rev_pref_lg_buf, NULL, NULL);
        step_state_internal(&rev_pref_st_buf, 9 + rev_pat, rev_pref_lg_buf, NULL, NULL);
        step_state_internal(&rev_pref_st_buf, 14 + rev_rhyme, rev_pref_lg_buf, NULL, NULL);
        if (n_pcjk > 0) {
            int tlen = n_pcjk > 6 ? 6 : n_pcjk;
            for (int i = 0; i < tlen; i++) step_state_internal(&rev_pref_st_buf, p_cjk[i], rev_pref_lg_buf, NULL, NULL);
        }
        step_state_internal(&rev_pref_st_buf, TOK_SEP, rev_pref_lg_buf, NULL, NULL);
    }

    /* 3. Initialize Beam 0: <BOS> <FORM> <PAT> <RHYME> [Theme/Acrostic/Palindrome chars] <SEP> */
    Beam *cur = beams_a;
    Beam *nxt = beams_b;
    for (int b = 0; b < MAX_BEAM; b++) { zero_mem(&cur[b], sizeof(Beam)); zero_mem(&nxt[b], sizeof(Beam)); }
    cur[0].active = 1;
    step_state_internal(&cur[0].st, TOK_BOS, beam_logits[0], NULL, NULL);
    step_state_internal(&cur[0].st, 5 + form_id, beam_logits[0], NULL, NULL);
    step_state_internal(&cur[0].st, 9 + pat_id, beam_logits[0], NULL, NULL);
    step_state_internal(&cur[0].st, 14 + rhyme_id, beam_logits[0], NULL, NULL);
    if ((mode == 1 || mode == 2 || mode == 3) && n_pcjk > 0) {
        int max_pref = (mode == 2) ? (n_lines < 8 ? n_lines : 8) : 6;
        int tlen = n_pcjk > max_pref ? max_pref : n_pcjk;
        for (int i = 0; i < tlen; i++) {
            step_state_internal(&cur[0].st, p_cjk[i], beam_logits[0], NULL, NULL);
            int s = ph_season(p_cjk[i]);
            if (s >= 1 && s <= 4) cur[0].season_mask |= (uint8_t)(1u << (s - 1));
        }
    }
    step_state_internal(&cur[0].st, TOK_SEP, beam_logits[0], NULL, NULL);
    int n_active = 1;

    /* 4. Regulated Line-by-Line Neural Beam Search */
    int prompt_cursor = 0;
    int n_acro = (mode == 2) ? (n_pcjk < n_lines ? n_pcjk : n_lines) : 0;

    for (int li = 0; li < n_lines; li++) {
        int ltype = PAT_TABLE[pat_id][li];
        int is_rhyme_line = (li % 2 == 1) || (li == 0 && (pat_id == 1 || pat_id == 3));
        int rev_li = n_lines - 1 - li;
        int rev_ltype = PAT_TABLE[rev_pat][rev_li];
        int is_rev_rhyme_line = (mode == 3) && ((rev_li % 2 == 1) || (rev_li == 0 && (rev_pat == 1 || rev_pat == 3)));
        int line_start_pos = cur[0].len;
        for (int b = 0; b < n_active; b++) cur[b].s0_strict_ze = 0;

        for (int col = 0; col < line_len; col++) {
            if (mode == 0 && prompt_cursor < n_pcjk) {
                uint16_t ptok = p_cjk[prompt_cursor++];
                for (int b = 0; b < n_active; b++) {
                    if (col == s0_idx) cur[b].s0_strict_ze = (!ph_can_ping(ptok) && ph_can_ze(ptok)) ? 1 : 0;
                    if (is_rhyme_line && col == line_len - 1 && cur[b].target_xinyun == 0) {
                        int xy = ph_xinyun(ptok);
                        if (xy > 0) cur[b].target_xinyun = (uint8_t)xy;
                    }
                    cur[b].toks[cur[b].len++] = ptok;
                    beam_record_cjk(&cur[b], ptok);
                    step_state_internal(&cur[b].st, ptok, beam_logits[b], NULL, NULL);
                }
                continue;
            }

            if (mode == 2 && col == 0 && li < n_acro) {
                uint16_t atok = p_cjk[li];
                for (int b = 0; b < n_active; b++) {
                    if (col == s0_idx) cur[b].s0_strict_ze = (!ph_can_ping(atok) && ph_can_ze(atok)) ? 1 : 0;
                    cur[b].toks[cur[b].len++] = atok;
                    beam_record_cjk(&cur[b], atok);
                    step_state_internal(&cur[b].st, atok, beam_logits[b], NULL, NULL);
                }
                continue;
            }

            int need_rhyme = (is_rhyme_line && col == line_len - 1) ? 1 : 0;
            int need_rev_rhyme = (is_rev_rhyme_line && col == 0) ? 1 : 0;
            Cand pool[MAX_BEAM * 6];
            int n_pool = 0;

            for (int b = 0; b < n_active; b++) {
                int need_tone = req_tone_at(line_len, ltype, col, cur[b].s0_strict_ze);
                if (mode == 3 && line_len == 7) {
                    int rev_col = line_len - 1 - col;
                    int rt_rev = req_tone_at(7, rev_ltype, rev_col, 0);
                    if (rev_ltype == 1 && col == 2) rt_rev = 1; /* Guarantee 避孤平 on reverse reading */
                    if (need_tone == 0) need_tone = rt_rev;
                }
                const float *lg = beam_logits[b];

                float mx = -1e30f;
                for (int v = CJK_START; v < cur_v; v++) if (lg[v] > mx) mx = lg[v];
                float se = 0.0f;
                for (int v = CJK_START; v < cur_v; v++) se += fast_expf(lg[v] - mx);
                float log_z = mx + fast_logf(se + 1e-12f);

                int has_dual = 0;
                if (need_rhyme && dual_rhyme && cur[b].target_xinyun > 0) {
                    for (int v = CJK_START; v < cur_v; v++) {
                        if (ph_rhyme_id(v) == rhyme_id && ph_rhyme_ok(v) && ph_xinyun(v) == cur[b].target_xinyun && !beam_has_used(&cur[b], (uint16_t)v)) {
                            int reserved = 0;
                            for (int ai = li + 1; ai < n_acro; ai++) if (p_cjk[ai] == (uint16_t)v) { reserved = 1; break; }
                            if (!reserved) { has_dual = 1; break; }
                        }
                    }
                }
                int has_rev_dual = 0;
                if (need_rev_rhyme && dual_rhyme && cur[b].rev_target_xinyun > 0) {
                    for (int v = CJK_START; v < cur_v; v++) {
                        if (ph_rhyme_id(v) == rev_rhyme && ph_rhyme_ok(v) && ph_xinyun(v) == cur[b].rev_target_xinyun && !beam_has_used(&cur[b], (uint16_t)v)) {
                            has_rev_dual = 1; break;
                        }
                    }
                }

                Cand topb[6];
                int nt = 0;
                for (int i = 0; i < 6; i++) topb[i].rank_score = -1e30f;

                int prev_tk = (cur[b].len > 0) ? cur[b].toks[cur[b].len - 1] : 0;
                int prev_season = (prev_tk >= CJK_START) ? ph_season(prev_tk) : 0;

                for (int v = CJK_START; v < cur_v; v++) {
                    if (beam_has_used(&cur[b], (uint16_t)v)) continue;
                    if (mode == 2) {
                        int reserved = 0;
                        for (int ai = li + 1; ai < n_acro; ai++) {
                            if (p_cjk[ai] == (uint16_t)v) { reserved = 1; break; }
                        }
                        if (reserved) continue;
                    }
                    if (need_tone == 1 && !ph_can_ping(v)) continue;
                    if (need_tone == 2 && !ph_can_ze(v)) continue;
                    if (need_rhyme) {
                        if (ph_rhyme_id(v) != rhyme_id || !ph_rhyme_ok(v)) continue;
                    }
                    if (need_rev_rhyme) {
                        if (ph_rhyme_id(v) != rev_rhyme || !ph_rhyme_ok(v)) continue;
                    }

                    float lp = lg[v] - log_z;
                    float bonus = 0.0f;
                    if (need_tone != 0 && ph_pure(v)) bonus += (need_rhyme || need_rev_rhyme) ? 1.50f : 0.45f;
                    if (ltype == 1 && ((line_len == 5 && col == 2) || (line_len == 7 && col == 4)) && !cur[b].s0_strict_ze && ph_can_ze(v)) {
                        bonus += 0.18f;
                    }
                    if (need_rhyme && dual_rhyme && cur[b].target_xinyun > 0) {
                        if (ph_xinyun(v) == cur[b].target_xinyun) bonus += 2.8f;
                        else if (has_dual) bonus -= 4.5f;
                    }
                    if (need_rev_rhyme && dual_rhyme && cur[b].rev_target_xinyun > 0) {
                        if (ph_xinyun(v) == cur[b].rev_target_xinyun) bonus += 2.4f;
                        else if (has_rev_dual) bonus -= 3.5f;
                    }
                    int sv = ph_season(v);
                    if (sv >= 1 && sv <= 4 && cur[b].season_mask != 0) {
                        if (!(cur[b].season_mask & (1u << (sv - 1)))) {
                            int idiom_ok = (prev_season == 1 && sv == 3 && col > 0);
                            if (!idiom_ok) bonus -= 4.0f;
                        }
                    }

                    float pure_sc = cur[b].pure_score + lp + bonus;
                    float noise_w = (col <= 1) ? (0.48f * temp) : ((need_rhyme || need_rev_rhyme) ? (0.14f * temp) : (0.22f * temp));
                    if (li >= 2) noise_w *= 0.65f;
                    float rank_sc = pure_sc + noise_w * rand_gumbel();

                    if (nt < 6 || rank_sc > topb[nt - 1].rank_score) {
                        int j = (nt < 6) ? nt++ : 5;
                        while (j > 0 && rank_sc > topb[j - 1].rank_score) {
                            topb[j] = topb[j - 1]; j--;
                        }
                        topb[j].beam_idx   = (int16_t)b;
                        topb[j].tok        = (uint16_t)v;
                        topb[j].pure_score = pure_sc;
                        topb[j].fwd_score  = cur[b].fwd_score + lp;
                        topb[j].rank_score = rank_sc;
                    }
                }
                for (int i = 0; i < nt; i++) pool[n_pool++] = topb[i];
            }

            if (n_pool == 0) return -2;

            int keep = n_pool < beam_w ? n_pool : beam_w;
            for (int i = 0; i < keep; i++) {
                int best = i;
                for (int j = i + 1; j < n_pool; j++) {
                    if (pool[j].rank_score > pool[best].rank_score) best = j;
                }
                if (best != i) { Cand tmp = pool[i]; pool[i] = pool[best]; pool[best] = tmp; }
            }

            for (int i = 0; i < keep; i++) {
                int src_b = pool[i].beam_idx;
                uint16_t tk = pool[i].tok;
                copy_mem(&nxt[i], &cur[src_b], sizeof(Beam));
                nxt[i].pure_score = pool[i].pure_score;
                nxt[i].fwd_score  = pool[i].fwd_score;
                nxt[i].rank_score = pool[i].rank_score;
                if (col == s0_idx) nxt[i].s0_strict_ze = (!ph_can_ping(tk) && ph_can_ze(tk)) ? 1 : 0;
                if (need_rhyme && nxt[i].target_xinyun == 0) {
                    int xy = ph_xinyun(tk);
                    if (xy > 0) nxt[i].target_xinyun = (uint8_t)xy;
                }
                if (need_rev_rhyme && nxt[i].rev_target_xinyun == 0) {
                    int xy = ph_xinyun(tk);
                    if (xy > 0) nxt[i].rev_target_xinyun = (uint8_t)xy;
                }
                nxt[i].toks[nxt[i].len++] = tk;
                beam_record_cjk(&nxt[i], tk);
                step_state_internal(&nxt[i].st, tk, beam_logits[i], NULL, NULL);
            }
            Beam *sw = cur; cur = nxt; nxt = sw;
            n_active = keep;
        }

        /* Mode 3 (回文诗): score reversed line with neural LM to prune non-reversible beams */
        if (mode == 3) {
            uint16_t rev_ln[8];
            for (int b = 0; b < n_active; b++) {
                for (int c = 0; c < line_len; c++) rev_ln[c] = cur[b].toks[line_start_pos + line_len - 1 - c];
                float rsc = score_rev_tokens_from_prefix(&rev_pref_st_buf, rev_pref_lg_buf, rev_ln, line_len);
                cur[b].pure_score += 0.80f * rsc;
            }
        }

        uint16_t punct = (li % 2 == 0) ? TOK_COMMA : TOK_DOT;
        for (int b = 0; b < n_active; b++) {
            cur[b].toks[cur[b].len++] = punct;
            step_state_internal(&cur[b].st, punct, beam_logits[b], NULL, NULL);
            if (li % 2 == 1 && li < n_lines - 1) {
                cur[b].toks[cur[b].len++] = TOK_NL;
                step_state_internal(&cur[b].st, TOK_NL, beam_logits[b], NULL, NULL);
            }
        }
    }

    /* Final winner selection (bidirectional full-poem re-ranking for mode==3!) */
    int win = 0;
    if (mode == 3) {
        float best_bi = -1e30f;
        uint16_t rev_full[MAX_OUT];
        for (int b = 0; b < n_active; b++) {
            int rlen = 0;
            int line_starts[8], p_i = 0;
            for (int li = 0; li < n_lines; li++) {
                line_starts[li] = p_i;
                p_i += line_len + 1 + ((li % 2 == 1 && li < n_lines - 1) ? 1 : 0);
            }
            for (int rli = 0; rli < n_lines; rli++) {
                int src_li = n_lines - 1 - rli;
                int st_p = line_starts[src_li];
                for (int c = 0; c < line_len; c++) rev_full[rlen++] = cur[b].toks[st_p + line_len - 1 - c];
                rev_full[rlen++] = (rli % 2 == 0) ? TOK_COMMA : TOK_DOT;
                if (rli % 2 == 1 && rli < n_lines - 1) rev_full[rlen++] = TOK_NL;
            }
            float full_rev = score_rev_tokens_from_prefix(&rev_pref_st_buf, rev_pref_lg_buf, rev_full, rlen);
            float bi = cur[b].fwd_score + 0.90f * full_rev;
            if (bi > best_bi) { best_bi = bi; win = b; }
        }
    } else {
        for (int b = 1; b < n_active; b++) {
            if (cur[b].pure_score > cur[win].pure_score) win = b;
        }
    }

    int out_len = cur[win].len;
    for (int i = 0; i < out_len; i++) composed_toks[i] = cur[win].toks[i];

    int rhyme_toks[5], n_rt = 0;
    int dual_ok = 1, zero_rep_ok = 1;
    int pos_idx = 0;
    for (int li = 0; li < n_lines; li++) {
        int is_rl = (li % 2 == 1) || (li == 0 && (pat_id == 1 || pat_id == 3));
        uint16_t end_c = cur[win].toks[pos_idx + line_len - 1];
        if (is_rl) rhyme_toks[n_rt++] = end_c;
        pos_idx += line_len + 1 + ((li % 2 == 1 && li < n_lines - 1) ? 1 : 0);
    }
    int xy0 = (n_rt > 0) ? ph_xinyun(rhyme_toks[0]) : 0;
    for (int i = 1; i < n_rt; i++) {
        if (xy0 == 0 || ph_xinyun(rhyme_toks[i]) != xy0) dual_ok = 0;
    }
    for (int i = 0; i < cur[win].n_used; i++) {
        for (int j = i + 1; j < cur[win].n_used; j++) {
            if (cur[win].used[i] == cur[win].used[j]) zero_rep_ok = 0;
        }
    }

    int main_season = 0;
    for (int s = 0; s < 4; s++) {
        if (cur[win].season_mask & (1u << s)) { main_season = s + 1; break; }
    }

    audit_info[0]  = out_len;
    audit_info[1]  = form_id;
    audit_info[2]  = pat_id;
    audit_info[3]  = rhyme_id;
    audit_info[4]  = xy0;
    audit_info[5]  = dual_ok;
    audit_info[6]  = zero_rep_ok;
    audit_info[7]  = 1;
    audit_info[8]  = (mode == 3) ? rev_rhyme : main_season;
    audit_info[9]  = (n_rt > 0) ? rhyme_toks[0] : 0;
    audit_info[10] = (n_rt > 1) ? rhyme_toks[1] : 0;
    audit_info[11] = n_rt;
    audit_info[12] = (int32_t)(cur[win].pure_score * 100.0f);
    audit_info[13] = (n_rt > 2) ? rhyme_toks[2] : 0;
    audit_info[14] = (n_rt > 3) ? rhyme_toks[3] : 0;
    audit_info[15] = (n_rt > 4) ? rhyme_toks[4] : 0;
    return out_len;
}

WASM_EXPORT float bench_tokens(int32_t n_toks) {
    reset_state();
    int32_t cur = 0;
    for (int32_t i = 0; i < n_toks; i++) {
        cur = step_token(cur);
        if (cur < CJK_START) cur = CJK_START + (i % 100);
    }
    return logits_buf[45] + telemetry[4];
}
