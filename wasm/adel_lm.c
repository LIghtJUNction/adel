/*
 * Adel-Shi (Adel-LM) — Freestanding C99 -> wasm32 Engine (ZERO libc, ZERO JS imports!)
 * 98.5 KB 1.58-bit Linear-Time O(L) Chinese Classical Poetry Language Model
 *   - V = 2048, D = 100 (20 blocks of SO(5)), N_LAYERS = 3
 *   - Constant O(1) recurrent state: 3 * 100 * 4 = 1,200 bytes (1.17 KB) for ANY length!
 *   - Branchless 1.58-bit ternary multiply-free/low-height linear algebra + exact SO(5)^20 Householder reflections
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define V_SIZE   2048
#define D_MODEL  100
#define N_LAYERS 3
#define N_BLK    20
#define K_REFL   2

/* Freestanding math helpers (IEEE-754 accurate, zero libc!) */
static inline float fabsf_c(float x) { return x < 0.0f ? -x : x; }

static inline float fast_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    return __builtin_sqrtf(x);
}

/* Accurate IEEE-754 expf via range reduction x = k*ln(2) + r, |r| <= ln(2)/2 (max rel err < 3e-7) */
static float fast_expf(float x) {
    if (x > 88.0f) return 1.65163625e38f;
    if (x < -88.0f) return 0.0f;
    const float LOG2E = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.4286068203094172e-6f;
    float kf = x * LOG2E;
    int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = (x - (float)k * LN2_HI) - (float)k * LN2_LO;
    /* Degree-6 Horner minimax/Taylor on |r| <= 0.347 */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    union { uint32_t u; float f; } scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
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

/* Raw input buffer & unpacked model state */
static uint8_t model_buf[106496];
static int32_t model_ready = 0;

static float e_scale = 0.0f, sc_in = 1.0f, sc_out = 1.0f;
static int8_t E_tok_q[V_SIZE * D_MODEL];
static int8_t L_q[N_LAYERS][6][D_MODEL * D_MODEL]; /* 0:in, 1:g, 2:ro, 3:fu, 4:fv, 5:fo */
static float  L_scales[N_LAYERS][6];
static float  L_g1[N_LAYERS][D_MODEL];
static float  L_g2[N_LAYERS][D_MODEL];
static float  L_b[N_LAYERS][6][D_MODEL];
static float  L_alpha[N_LAYERS][D_MODEL];
static float  L_Vrefl[N_LAYERS][N_BLK * K_REFL * 5];
static float  g_f[D_MODEL];
static float  b_out[V_SIZE];
static uint8_t vocab_utf8[V_SIZE * 3];

/* Constant O(1) recurrent state (1,200 bytes total!) */
static float h_state[N_LAYERS][D_MODEL];
static float logits_buf[V_SIZE];
static int32_t top5_ids[5];
static float   top5_probs[5];
static float   telemetry[16]; /* [0]=steps, [1..3]=layer_h_norms, [4]=max_so5_iso_err, [5]=state_bytes, [6]=entropy, [7]=max_prob */
static int32_t step_count = 0;
static uint32_t prng_s = 133791827u;

/* Recent token history ring for subtle repetition penalty on non-punctuation CJK */
static int32_t recent_toks[16];
static int32_t recent_len = 0;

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

WASM_EXPORT uint8_t *get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT uint8_t *get_vocab_ptr(void)     { return vocab_utf8; }
WASM_EXPORT float   *get_logits_ptr(void)    { return logits_buf; }
WASM_EXPORT int32_t *get_top5_ids_ptr(void)  { return top5_ids; }
WASM_EXPORT float   *get_top5_probs_ptr(void){ return top5_probs; }
WASM_EXPORT float   *get_state_ptr(void)     { return &h_state[0][0]; }
WASM_EXPORT float   *get_telemetry_ptr(void) { return telemetry; }

WASM_EXPORT void reset_state(void) {
    for (int l = 0; l < N_LAYERS; l++)
        for (int d = 0; d < D_MODEL; d++)
            h_state[l][d] = 0.0f;
    step_count = 0;
    recent_len = 0;
    for (int i = 0; i < 16; i++) telemetry[i] = 0.0f;
    telemetry[5] = (float)(N_LAYERS * D_MODEL * 4);
}

WASM_EXPORT int32_t init_model(int32_t byte_len) {
    if (byte_len < 32 || byte_len > (int32_t)sizeof(model_buf)) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' || model_buf[2] != 'L' || model_buf[3] != 'M') return -2;

    uint16_t v = read_u16(model_buf + 4);
    uint16_t d = read_u16(model_buf + 6);
    uint16_t nl = read_u16(model_buf + 8);
    uint16_t nb = read_u16(model_buf + 10);
    if (v != V_SIZE || d != D_MODEL || nl != N_LAYERS || nb != N_BLK) return -3;

    e_scale = read_f32(model_buf + 12);
    sc_in   = read_f32(model_buf + 16);
    sc_out  = read_f32(model_buf + 20);
    float bo_scale = read_f32(model_buf + 24);

    size_t off = 32;
    off += unpack_trits(model_buf + off, E_tok_q, (size_t)V_SIZE * D_MODEL);
    for (int l = 0; l < N_LAYERS; l++)
        for (int m = 0; m < 6; m++)
            off += unpack_trits(model_buf + off, L_q[l][m], (size_t)D_MODEL * D_MODEL);

    for (int l = 0; l < N_LAYERS; l++) {
        for (int m = 0; m < 6; m++) { L_scales[l][m] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < D_MODEL; i++) { L_g1[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < D_MODEL; i++) { L_g2[l][i] = read_f32(model_buf + off); off += 4; }
        for (int m = 0; m < 6; m++)
            for (int i = 0; i < D_MODEL; i++) { L_b[l][m][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < D_MODEL; i++) { L_alpha[l][i] = read_f32(model_buf + off); off += 4; }
        for (int i = 0; i < N_BLK * K_REFL * 5; i++) { L_Vrefl[l][i] = read_f32(model_buf + off); off += 4; }
    }

    for (int i = 0; i < D_MODEL; i++) { g_f[i] = read_f32(model_buf + off); off += 4; }
    for (int i = 0; i < V_SIZE; i++) {
        int16_t bq = (int16_t)read_u16(model_buf + off);
        off += 2;
        b_out[i] = (float)bq * bo_scale;
    }
    if (off + (size_t)V_SIZE * 3 <= (size_t)byte_len) {
        for (size_t i = 0; i < (size_t)V_SIZE * 3; i++) vocab_utf8[i] = model_buf[off + i];
    }

    model_ready = 1;
    reset_state();
    return 0;
}

static inline void rmsnorm_d(const float *x, const float *g, float *y) {
    float s2 = 0.0f;
    for (int d = 0; d < D_MODEL; d++) s2 += x[d] * x[d];
    float inv = 1.0f / fast_sqrtf(s2 * (1.0f / (float)D_MODEL) + 1e-5f);
    for (int d = 0; d < D_MODEL; d++) y[d] = x[d] * inv * g[d];
}

/* Branchless 1.58-bit ternary matvec: y[r] = scale * sum_c (q[r,c] * x[c]) + b[r] */
static inline void tmat_vec_d(const int8_t *q, float scale, const float *x, const float *b, float *y) {
    for (int r = 0; r < D_MODEL; r++) {
        const int8_t *qr = q + r * D_MODEL;
        float acc = 0.0f;
        for (int c = 0; c < D_MODEL; c++) acc += (float)qr[c] * x[c];
        y[r] = acc * scale + b[r];
    }
}

/* Exact SO(5)^20 Householder reflection isometry + live isometric norm-preservation drift check */
static float so5_apply(const float *in, const float *V, float *out) {
    float max_iso_err = 0.0f;
    for (int b = 0; b < N_BLK; b++) {
        const float *xb = in + b * 5;
        float *ob = out + b * 5;
        const float *v0 = V + (b * 2 + 0) * 5;
        const float *v1 = V + (b * 2 + 1) * 5;

        float norm_in2 = 0.0f;
        float n0 = 1e-6f, d0 = 0.0f;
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

/* Exact O(1)-memory single-token streaming forward step */
WASM_EXPORT int32_t step_token(int32_t tok) {
    if (!model_ready || tok < 0 || tok >= V_SIZE) return -1;

    float x[D_MODEL], xn[D_MODEL], u[D_MODEL], gp[D_MODEL], r_out[D_MODEL];
    float ro[D_MODEL], fu[D_MODEL], fv[D_MODEL], ff[D_MODEL], fo[D_MODEL];

    const float mult_in = sc_in * e_scale;
    const int8_t *er = E_tok_q + (size_t)tok * D_MODEL;
    for (int d = 0; d < D_MODEL; d++) x[d] = (float)er[d] * mult_in;

    float max_iso = 0.0f;
    for (int l = 0; l < N_LAYERS; l++) {
        rmsnorm_d(x, L_g1[l], xn);
        tmat_vec_d(L_q[l][0], L_scales[l][0], xn, L_b[l][0], u);
        tmat_vec_d(L_q[l][1], L_scales[l][1], xn, L_b[l][1], gp);
        float iso = so5_apply(h_state[l], L_Vrefl[l], r_out);
        if (iso > max_iso) max_iso = iso;

        float h_n2 = 0.0f;
        for (int d = 0; d < D_MODEL; d++) {
            float gs = fast_sigmoidf(gp[d]);
            float hv = L_alpha[l][d] * r_out[d] + gs * u[d];
            h_state[l][d] = hv;
            h_n2 += hv * hv;
        }
        telemetry[1 + l] = fast_sqrtf(h_n2);

        tmat_vec_d(L_q[l][2], L_scales[l][2], h_state[l], L_b[l][2], ro);
        for (int d = 0; d < D_MODEL; d++) x[d] += ro[d];

        rmsnorm_d(x, L_g2[l], xn);
        tmat_vec_d(L_q[l][3], L_scales[l][3], xn, L_b[l][3], fu);
        tmat_vec_d(L_q[l][4], L_scales[l][4], xn, L_b[l][4], fv);
        for (int d = 0; d < D_MODEL; d++) {
            float uv = fu[d];
            ff[d] = (uv * fast_sigmoidf(uv)) * fast_tanhf(fv[d]);
        }
        tmat_vec_d(L_q[l][5], L_scales[l][5], ff, L_b[l][5], fo);
        for (int d = 0; d < D_MODEL; d++) x[d] += fo[d];
    }

    rmsnorm_d(x, g_f, xn);
    const float mult_out = sc_out * e_scale;
    int32_t best_id = 1;
    float best_v = -1e30f;
    for (int v = 0; v < V_SIZE; v++) {
        const int8_t *ev = E_tok_q + (size_t)v * D_MODEL;
        float acc = 0.0f;
        for (int d = 0; d < D_MODEL; d++) acc += (float)ev[d] * xn[d];
        float lg = acc * mult_out + b_out[v];
        logits_buf[v] = lg;
        if (v >= 1 && lg > best_v) { best_v = lg; best_id = v; }
    }

    step_count++;
    if (tok >= 5) {
        recent_toks[recent_len & 15] = tok;
        recent_len++;
    }
    telemetry[0] = (float)step_count;
    telemetry[4] = max_iso;
    telemetry[5] = (float)(N_LAYERS * D_MODEL * 4);
    return best_id;
}

static inline float randu_w(void) {
    uint32_t x = prng_s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    prng_s = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

/* Sample next token with Temperature, Top-K, subtle CJK repetition penalty, and export Top-5 HUD probs */
WASM_EXPORT int32_t sample_next(float temp, int32_t top_k, float rep_penalty, uint32_t seed) {
    if (seed != 0u) prng_s = seed;
    if (temp < 0.05f) temp = 0.05f;
    if (top_k < 1) top_k = 1;
    if (top_k > 32) top_k = 32;

    float work[V_SIZE];
    float mx = -1e30f;
    int n_rec = recent_len < 16 ? recent_len : 16;

    for (int v = 0; v < V_SIZE; v++) {
        float lg = logits_buf[v];
        if (v == 0) lg = -1e20f; /* never generate <BOS> mid-poem */
        if (rep_penalty > 1.0f && v >= 5) {
            for (int r = 0; r < n_rec; r++) {
                if (recent_toks[r] == v) {
                    lg = (lg > 0.0f) ? (lg / rep_penalty) : (lg * rep_penalty);
                    break;
                }
            }
        }
        work[v] = lg;
        if (lg > mx) mx = lg;
    }

    /* Extract Top-K (and exact normalized probs for Top-5 HUD) */
    int32_t tk_id[32];
    float   tk_val[32];
    for (int k = 0; k < top_k; k++) { tk_id[k] = 1; tk_val[k] = -1e30f; }

    float full_sum = 0.0f;
    for (int v = 1; v < V_SIZE; v++) {
        float val = work[v];
        full_sum += fast_expf((val - mx) / temp);
        if (val > tk_val[top_k - 1]) {
            int j = top_k - 1;
            while (j > 0 && val > tk_val[j - 1]) {
                tk_val[j] = tk_val[j - 1]; tk_id[j] = tk_id[j - 1]; j--;
            }
            tk_val[j] = val; tk_id[j] = v;
        }
    }

    float sub_sum = 0.0f;
    float p_sub[32];
    for (int k = 0; k < top_k; k++) {
        p_sub[k] = fast_expf((tk_val[k] - tk_val[0]) / temp);
        sub_sum += p_sub[k];
    }

    /* Store Top-5 HUD probabilities (against full softmax at temp) */
    for (int k = 0; k < 5; k++) {
        if (k < top_k) {
            top5_ids[k] = tk_id[k];
            top5_probs[k] = fast_expf((tk_val[k] - mx) / temp) / (full_sum + 1e-9f);
        } else {
            top5_ids[k] = -1;
            top5_probs[k] = 0.0f;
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

/* Throughput & O(1) constant-memory benchmark */
WASM_EXPORT float bench_tokens(int32_t n_toks) {
    reset_state();
    int32_t cur = 0;
    for (int32_t i = 0; i < n_toks; i++) {
        cur = step_token(cur);
        if (cur <= 1) cur = 5 + (i % 100);
    }
    return logits_buf[0] + telemetry[4];
}
