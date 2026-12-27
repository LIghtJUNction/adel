/*
 * Adel-Zuowen — Freestanding C99 -> wasm32 Engine (ZERO libc, ZERO JS imports!)
 * ~295 KB 1.58-bit Linear-Time O(1)-State Chinese Gaokao Essay Language Model (1.29M params)
 *   - V = 2048 (Chinese subword/idiom vocab), D = 180 (36 blocks of SO(5)), N_LAYERS = 4
 *   - Persistent Topic-Anchor Injection: W_top[l] @ RMSNorm(mean_emb(prompt))
 *   - Constant O(1) recurrent state: 4 * 180 * 4 = 2,880 bytes (2.81 KB) for ANY length!
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define V_SIZE   2048
#define D_MODEL  180
#define N_LAYERS 4
#define N_BLK    36
#define K_REFL   2

static inline float fabsf_c(float x) { return x < 0.0f ? -x : x; }
static inline float fast_sqrtf(float x) { return (x <= 0.0f) ? 0.0f : __builtin_sqrtf(x); }

/* Accurate IEEE-754 expf (max rel err < 3e-7) */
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

/* Fast log2f for live Shannon entropy HUD */
static float fast_log2f(float x) {
    if (x <= 1e-12f) return -40.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u; /* m in [1, 2) */
    float m = v.f - 1.0f;
    /* Pade/Taylor approx for log2(1+m) on [0,1) */
    float l = m * (1.4426950f + m * (-0.7213475f + m * (0.4808983f + m * (-0.3606738f + m * 0.2885390f))));
    return (float)e + l;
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

/* Buffers */
static uint8_t  model_buf[360448]; /* 352 KB */
static int32_t  model_ready = 0;
static int32_t  vocab_off = 0, vocab_len = 0;

static float  e_scale = 0.0f, sc_in = 1.0f, sc_out = 1.0f;
static int8_t E_tok_q[V_SIZE * D_MODEL];
/* 0:W_in, 1:W_g, 2:W_ro, 3:W_top, 4:W_fu, 5:W_fv, 6:W_fo */
static int8_t L_q[N_LAYERS][7][D_MODEL * D_MODEL];
static float  L_scales[N_LAYERS][7];
static float  L_g1[N_LAYERS][D_MODEL];
static float  L_g2[N_LAYERS][D_MODEL];
/* 0:in, 1:g, 2:ro, 3:fu, 4:fv, 5:fo */
static float  L_b[N_LAYERS][6][D_MODEL];
static float  L_alpha[N_LAYERS][D_MODEL];
static float  L_Vrefl[N_LAYERS][N_BLK * K_REFL * 5];
static float  g_f[D_MODEL];
static float  b_out[V_SIZE];

/* Persistent Topic-Anchor State + Constant O(1) Recurrent State (2,880 B!) */
static uint16_t prompt_buf[256];
static float topic_emb[D_MODEL];
static float topic_bias[N_LAYERS][D_MODEL];
static float h_state[N_LAYERS][D_MODEL];

static float   logits_buf[V_SIZE];
static int32_t top5_ids[5];
static float   top5_probs[5];
static float   telemetry[16]; /* [0]=steps, [1..4]=h_norms, [5]=max_iso_err, [6]=state_bytes, [7]=max_prob, [8]=entropy_bits */
static int32_t step_count = 0;
static uint32_t prng_s = 2026122719u;

static int32_t recent_toks[64];
static int32_t recent_len = 0;
static int32_t last_tok = -1;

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

WASM_EXPORT uint8_t  *get_model_buf_ptr(void)  { return model_buf; }
WASM_EXPORT int32_t   get_vocab_off(void)      { return vocab_off; }
WASM_EXPORT int32_t   get_vocab_len(void)      { return vocab_len; }
WASM_EXPORT uint16_t *get_prompt_buf_ptr(void) { return prompt_buf; }
WASM_EXPORT float    *get_logits_ptr(void)     { return logits_buf; }
WASM_EXPORT int32_t  *get_top5_ids_ptr(void)   { return top5_ids; }
WASM_EXPORT float    *get_top5_probs_ptr(void) { return top5_probs; }
WASM_EXPORT float    *get_state_ptr(void)      { return &h_state[0][0]; }
WASM_EXPORT float    *get_telemetry_ptr(void)  { return telemetry; }

WASM_EXPORT void reset_state(void) {
    for (int l = 0; l < N_LAYERS; l++) {
        for (int d = 0; d < D_MODEL; d++) {
            h_state[l][d] = 0.0f;
            topic_bias[l][d] = 0.0f;
        }
    }
    step_count = 0;
    recent_len = 0;
    last_tok = -1;
    for (int i = 0; i < 16; i++) telemetry[i] = 0.0f;
    telemetry[6] = (float)(N_LAYERS * D_MODEL * 4);
}

WASM_EXPORT int32_t init_model(int32_t byte_len) {
    if (byte_len < 32 || byte_len > (int32_t)sizeof(model_buf)) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'Z' || model_buf[2] != 'W' || model_buf[3] != 'N') return -2;

    uint16_t v  = read_u16(model_buf + 4);
    uint16_t d  = read_u16(model_buf + 6);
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
        for (int m = 0; m < 7; m++)
            off += unpack_trits(model_buf + off, L_q[l][m], (size_t)D_MODEL * D_MODEL);

    for (int l = 0; l < N_LAYERS; l++) {
        for (int m = 0; m < 7; m++) { L_scales[l][m] = read_f32(model_buf + off); off += 4; }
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

    vocab_off = (int32_t)off;
    vocab_len = byte_len - (int32_t)off;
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

static inline void tmat_vec_d(const int8_t *q, float scale, const float *x, const float *b, float *y) {
    for (int r = 0; r < D_MODEL; r++) {
        const int8_t *qr = q + r * D_MODEL;
        float acc = 0.0f;
        for (int c = 0; c < D_MODEL; c++) acc += (float)qr[c] * x[c];
        y[r] = acc * scale + (b ? b[r] : 0.0f);
    }
}

/* Compute persistent Topic-Anchor bias for all 4 layers from prompt_buf[0..p_len-1] */
WASM_EXPORT void set_topic_prompt(int32_t p_len) {
    if (!model_ready) return;
    if (p_len > 256) p_len = 256;
    for (int d = 0; d < D_MODEL; d++) topic_emb[d] = 0.0f;
    int cnt = 0;
    for (int i = 0; i < p_len; i++) {
        uint16_t tid = prompt_buf[i];
        if (tid < 8 || tid >= V_SIZE) continue;
        const int8_t *er = E_tok_q + (size_t)tid * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) topic_emb[d] += (float)er[d];
        cnt++;
    }
    if (cnt > 0) {
        float inv_c = 1.0f / (float)cnt;
        float s2 = 0.0f;
        for (int d = 0; d < D_MODEL; d++) { topic_emb[d] *= inv_c; s2 += topic_emb[d] * topic_emb[d]; }
        float inv_r = 1.0f / fast_sqrtf(s2 * (1.0f / (float)D_MODEL) + 1e-5f);
        for (int d = 0; d < D_MODEL; d++) topic_emb[d] *= inv_r;
    }
    for (int l = 0; l < N_LAYERS; l++) {
        tmat_vec_d(L_q[l][3], L_scales[l][3], topic_emb, NULL, topic_bias[l]);
    }
}

static float so5_apply(const float *in, const float *V, float *out) {
    float max_iso_err = 0.0f;
    for (int b = 0; b < N_BLK; b++) {
        const float *xb = in + b * 5;
        float *ob = out + b * 5;
        const float *v0 = V + (b * 2 + 0) * 5;
        const float *v1 = V + (b * 2 + 1) * 5;
        float norm_in2 = 0.0f, n0 = 1e-6f, d0 = 0.0f;
        for (int i = 0; i < 5; i++) { norm_in2 += xb[i]*xb[i]; n0 += v0[i]*v0[i]; d0 += xb[i]*v0[i]; }
        float c0 = 2.0f * d0 / n0;
        float mb[5];
        for (int i = 0; i < 5; i++) mb[i] = xb[i] - c0 * v0[i];
        float n1 = 1e-6f, d1 = 0.0f;
        for (int i = 0; i < 5; i++) { n1 += v1[i]*v1[i]; d1 += mb[i]*v1[i]; }
        float c1 = 2.0f * d1 / n1;
        float norm_out2 = 0.0f;
        for (int i = 0; i < 5; i++) { ob[i] = mb[i] - c1 * v1[i]; norm_out2 += ob[i]*ob[i]; }
        float err = fabsf_c(fast_sqrtf(norm_out2) - fast_sqrtf(norm_in2));
        if (err > max_iso_err) max_iso_err = err;
    }
    return max_iso_err;
}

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
            float hv = L_alpha[l][d] * r_out[d] + gs * (u[d] + topic_bias[l][d]);
            h_state[l][d] = hv;
            h_n2 += hv * hv;
        }
        telemetry[1 + l] = fast_sqrtf(h_n2);

        tmat_vec_d(L_q[l][2], L_scales[l][2], h_state[l], L_b[l][2], ro);
        for (int d = 0; d < D_MODEL; d++) x[d] += ro[d];

        rmsnorm_d(x, L_g2[l], xn);
        tmat_vec_d(L_q[l][4], L_scales[l][4], xn, L_b[l][3], fu);
        tmat_vec_d(L_q[l][5], L_scales[l][5], xn, L_b[l][4], fv);
        for (int d = 0; d < D_MODEL; d++) {
            float uv = fu[d];
            ff[d] = (uv * fast_sigmoidf(uv)) * fast_tanhf(fv[d]);
        }
        tmat_vec_d(L_q[l][6], L_scales[l][6], ff, L_b[l][5], fo);
        for (int d = 0; d < D_MODEL; d++) x[d] += fo[d];
    }

    rmsnorm_d(x, g_f, xn);
    const float mult_out = sc_out * e_scale;
    int32_t best_id = 8;
    float best_v = -1e30f;
    for (int v = 0; v < V_SIZE; v++) {
        const int8_t *ev = E_tok_q + (size_t)v * D_MODEL;
        float acc = 0.0f;
        for (int d = 0; d < D_MODEL; d++) acc += (float)ev[d] * xn[d];
        float lg = acc * mult_out + b_out[v];
        logits_buf[v] = lg;
        if (v >= 2 && lg > best_v) { best_v = lg; best_id = v; }
    }

    step_count++;
    last_tok = tok;
    if (tok >= 7) {
        recent_toks[recent_len & 63] = tok;
        recent_len++;
    }
    telemetry[0] = (float)step_count;
    telemetry[5] = max_iso;
    telemetry[6] = (float)(N_LAYERS * D_MODEL * 4);
    return best_id;
}

static inline float randu_w(void) {
    uint32_t x = prng_s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    prng_s = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

/* Sample next token with Temperature, Top-K, Top-P (Nucleus), 64-token Repetition Penalty, and Top-5 HUD */
WASM_EXPORT int32_t sample_next(float temp, int32_t top_k, float top_p, float rep_penalty, uint32_t seed, int32_t allow_eos) {
    if (seed != 0u) prng_s = seed;
    if (temp < 0.05f) temp = 0.05f;
    if (top_k < 1) top_k = 1;
    if (top_k > 48) top_k = 48;
    if (top_p < 0.1f) top_p = 0.1f;
    if (top_p > 1.0f) top_p = 1.0f;

    float work[V_SIZE];
    float mx = -1e30f;
    int n_rec = recent_len < 64 ? recent_len : 64;

    for (int v = 0; v < V_SIZE; v++) {
        float lg = logits_buf[v];
        /* Ban control markers 0,1,4,5,6 during body generation; prevent back-to-back '、'(7) or '\n'(3) */
        if (v == 0 || v == 1 || (v >= 4 && v <= 6) || (!allow_eos && v == 2) ||
            (v == 7 && last_tok == 7) || (v == 3 && last_tok == 3)) {
            lg = -1e20f;
        } else if (rep_penalty > 1.0f && v >= 7) {
            int hits = 0;
            for (int r = 0; r < n_rec; r++) if (recent_toks[r] == v) hits++;
            if (hits > 0) {
                float pen = rep_penalty + 0.04f * (float)(hits > 5 ? 5 : hits - 1);
                if (v == 7) pen += 0.35f * (float)hits;
                lg = (lg > 0.0f) ? (lg / pen) : (lg * pen);
            }
        }
        work[v] = lg;
        if (lg > mx) mx = lg;
    }

    int32_t tk_id[48];
    float   tk_val[48];
    for (int k = 0; k < top_k; k++) { tk_id[k] = 8; tk_val[k] = -1e30f; }

    float full_sum = 0.0f;
    for (int v = 2; v < V_SIZE; v++) {
        if (v >= 4 && v <= 6) continue;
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
    for (int k = top_k; k < 5; k++) { top5_ids[k] = -1; top5_probs[k] = 0.0f; }
    telemetry[7] = top5_probs[0];
    telemetry[8] = ent;

    float r = randu_w() * sub_sum, acc = 0.0f;
    for (int k = 0; k < eff_k; k++) {
        acc += p_sub[k];
        if (r <= acc) return tk_id[k];
    }
    return tk_id[0];
}

WASM_EXPORT float bench_tokens(int32_t n_toks) {
    reset_state();
    int32_t cur = 1;
    for (int32_t i = 0; i < n_toks; i++) {
        cur = step_token(cur);
        if (cur < 8) cur = 8 + (i % 100);
    }
    return logits_buf[0] + telemetry[5];
}
