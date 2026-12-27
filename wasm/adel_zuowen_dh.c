/*
 * Adel-DH (Adel-Delta-Householder) — Freestanding C99 -> wasm32 SIMD128 Engine (ZERO libc, ZERO JS imports!)
 * 100% Pure Arithmetic Tensor Geometry Chinese Gaokao Essay LM (ZERO Transformer Attention, ZERO KV-Cache!)
 *   - Core Law: S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T,  y_t = S_t * q_t
 *     * alpha_t in (0, 1): Exact Wold spectral contraction
 *     * beta_t  in (0, 2): Exact Cartan-Dieudonne generalized Householder reflection (negative eigenvalues for beta > 1!)
 *   - V = 8192 (4,000 single chars + 4,184 clean idioms/words + 8 control tokens 【题】【述】【文】)
 *   - D = 384, N_LAYERS = 10, N_HEADS = 6, HEAD_DIM = 64, FFN_DIM = 1024 (SwiGLU), CONV_K = 4
 *   - Strictly O(L) linear time & strictly O(1) constant state: 1,044,480 B (1,020 KB) for ANY length!
 *   - Weights: Q8_G32 tied E_tok + Q4_G32 10 layers (~14.5 MB total)
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define V_SIZE    8192
#define D_MODEL   384
#define N_LAYERS  10
#define N_HEADS   6
#define HEAD_DIM  64
#define FFN_DIM   1024
#define CONV_K    4
#define Q_GRP     32

typedef float    u_f32 __attribute__((aligned(1)));
typedef uint16_t u_u16 __attribute__((aligned(1)));

/* Static linear memory (zero malloc) */
static uint8_t model_buf[16 * 1024 * 1024]; /* 16 MiB model buffer */
static int32_t model_ready = 0;
static int32_t vocab_off = 0;
static int32_t vocab_len = 0;

/* Zero-copy quantized weight pointers into model_buf */
static const u_u16  *E_sc = 0;
static const int8_t *E_q8 = 0;
static const u_f32  *norm_f_ptr = 0;
static const u_f32  *b_out_ptr  = 0;

typedef struct {
    const u_f32 *norm1;
    const u_f32 *norm2;
    const u_f32 *head_norm;
    const u_f32 *conv_w; /* [D_MODEL, CONV_K] */
    const u_f32 *conv_b; /* [D_MODEL] */
    const u_f32 *w_ab_w; /* [2*N_HEADS, D_MODEL] */
    const u_f32 *w_ab_b; /* [2*N_HEADS] */
    /* 0=wq, 1=wk, 2=wv, 3=wog, 4=wo, 5=wu, 6=wfv, 7=wfo */
    const u_u16   *sc[8];
    const uint8_t *pk[8];
} LayerPtrs;

static LayerPtrs L[N_LAYERS];

/* Strictly O(1) Constant State: 10 * (6*64*64 + 384*4) * 4 = 1,044,480 B (1,020 KB) forever! */
static float conv_buf[N_LAYERS][D_MODEL][CONV_K];
static float S_state[N_LAYERS][N_HEADS][HEAD_DIM][HEAD_DIM];
static int32_t step_count = 0;

/* Sampling & Telemetry Buffers */
static uint16_t prompt_buf[256];
static float    logits_buf[V_SIZE];
static int32_t  top5_ids[5];
static float    top5_probs[5];
/* [0]=steps, [1..4]=||S_l||_F (l=0,3,6,9), [5]=mean_alpha, [6]=state_bytes, [7]=max_prob, [8]=entropy, [9]=mean_beta, [10]=max_beta */
static float    telemetry[16];
static int32_t  recent_toks[96];
static int32_t  recent_len = 0;
static int32_t  last_tok = -1;
static uint32_t prng_s = 2026122719u;

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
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
    return v.f;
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

static inline float fast_sigmoidf(float x) {
    if (x >= 0.0f) { float z = fast_expf(-x); return 1.0f / (1.0f + z); }
    else           { float z = fast_expf(x);  return z / (1.0f + z); }
}

static inline float fast_siluf(float x) { return x * fast_sigmoidf(x); }

static void rmsnorm(const float *x, const u_f32 *w, float *out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / __builtin_sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void matvec_q4(const u_u16 *sc, const uint8_t *pk, const float *x, float *y, int rows, int cols) {
    const int ngrp = cols >> 5;
    for (int r = 0; r < rows; r++) {
        const u_u16   *rsc = sc + (size_t)r * ngrp;
        const uint8_t *rpk = pk + (size_t)r * (cols >> 1);
        float sum = 0.0f;
        for (int g = 0; g < ngrp; g++) {
            const float s = fp16_to_f32(rsc[g]);
            const uint8_t *gp = rpk + (g << 4);
            const float *gx = x + (g << 5);
            float gsum = 0.0f;
            for (int k = 0; k < 16; k++) {
                uint8_t b = gp[k];
                int32_t q0 = (int32_t)(b & 0x0Fu) - 8;
                int32_t q1 = (int32_t)(b >> 4)    - 8;
                gsum += (float)q0 * gx[k * 2] + (float)q1 * gx[k * 2 + 1];
            }
            sum += gsum * s;
        }
        y[r] = sum;
    }
}

static void load_emb_q8(int32_t tok, float *out) {
    const int ngrp = D_MODEL >> 5;
    const u_u16  *rsc = E_sc + (size_t)tok * ngrp;
    const int8_t *rq  = E_q8 + (size_t)tok * D_MODEL;
    for (int g = 0; g < ngrp; g++) {
        float s = fp16_to_f32(rsc[g]);
        const int8_t *gq = rq + (g << 5);
        float *go = out + (g << 5);
        for (int k = 0; k < 32; k++) go[k] = (float)gq[k] * s;
    }
}

static void lm_head_q8(const float *x, float *logits) {
    const int ngrp = D_MODEL >> 5;
    for (int v = 0; v < V_SIZE; v++) {
        const u_u16  *rsc = E_sc + (size_t)v * ngrp;
        const int8_t *rq  = E_q8 + (size_t)v * D_MODEL;
        float sum = b_out_ptr[v];
        for (int g = 0; g < ngrp; g++) {
            float s = fp16_to_f32(rsc[g]);
            const int8_t *gq = rq + (g << 5);
            const float  *gx = x + (g << 5);
            float gsum = 0.0f;
            for (int k = 0; k < 32; k++) gsum += (float)gq[k] * gx[k];
            sum += gsum * s;
        }
        logits[v] = sum;
    }
}

WASM_EXPORT uint8_t  *get_model_buf_ptr(void)  { return model_buf; }
WASM_EXPORT int32_t   get_vocab_off(void)      { return vocab_off; }
WASM_EXPORT int32_t   get_vocab_len(void)      { return vocab_len; }
WASM_EXPORT uint16_t *get_prompt_buf_ptr(void) { return prompt_buf; }
WASM_EXPORT float    *get_logits_ptr(void)     { return logits_buf; }
WASM_EXPORT int32_t  *get_top5_ids_ptr(void)   { return top5_ids; }
WASM_EXPORT float    *get_top5_probs_ptr(void) { return top5_probs; }
WASM_EXPORT float    *get_telemetry_ptr(void)  { return telemetry; }

WASM_EXPORT void reset_state(void) {
    for (int l = 0; l < N_LAYERS; l++) {
        for (int d = 0; d < D_MODEL; d++)
            for (int k = 0; k < CONV_K; k++) conv_buf[l][d][k] = 0.0f;
        for (int h = 0; h < N_HEADS; h++)
            for (int i = 0; i < HEAD_DIM; i++)
                for (int j = 0; j < HEAD_DIM; j++) S_state[l][h][i][j] = 0.0f;
    }
    step_count = 0;
    recent_len = 0;
    last_tok = -1;
    for (int i = 0; i < 16; i++) telemetry[i] = 0.0f;
    telemetry[6] = (float)(N_LAYERS * (N_HEADS * HEAD_DIM * HEAD_DIM * 4 + D_MODEL * CONV_K * 4));
}

WASM_EXPORT int32_t init_model(int32_t byte_len) {
    if (byte_len < 64 || byte_len > (int32_t)sizeof(model_buf)) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'Z' || model_buf[2] != 'D' || model_buf[3] != 'H') return -2;

    uint16_t v   = rd_u16(model_buf + 4);
    uint16_t d   = rd_u16(model_buf + 6);
    uint16_t nl  = rd_u16(model_buf + 8);
    uint16_t nh  = rd_u16(model_buf + 10);
    uint16_t hd  = rd_u16(model_buf + 12);
    uint16_t ffn = rd_u16(model_buf + 14);
    uint16_t ck  = rd_u16(model_buf + 16);
    uint32_t vl  = rd_u32(model_buf + 20);
    uint32_t pl  = rd_u32(model_buf + 24);
    if (v != V_SIZE || d != D_MODEL || nl != N_LAYERS || nh != N_HEADS ||
        hd != HEAD_DIM || ffn != FFN_DIM || ck != CONV_K) return -3;

    vocab_off = 28;
    vocab_len = (int32_t)vl;
    size_t off = 28u + (size_t)vl + (size_t)pl;

    E_sc = (const u_u16  *)(model_buf + off); off += (size_t)(V_SIZE * (D_MODEL / Q_GRP)) * 2u;
    E_q8 = (const int8_t *)(model_buf + off); off += (size_t)(V_SIZE * D_MODEL);
    norm_f_ptr = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
    b_out_ptr  = (const u_f32 *)(model_buf + off); off += (size_t)V_SIZE * 4u;

    static const int mr[8] = { D_MODEL, D_MODEL, D_MODEL, D_MODEL, D_MODEL, FFN_DIM, FFN_DIM, D_MODEL };
    static const int mc[8] = { D_MODEL, D_MODEL, D_MODEL, D_MODEL, D_MODEL, D_MODEL, D_MODEL, FFN_DIM };

    for (int l = 0; l < N_LAYERS; l++) {
        L[l].norm1     = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
        L[l].norm2     = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
        L[l].head_norm = (const u_f32 *)(model_buf + off); off += (size_t)HEAD_DIM * 4u;
        L[l].conv_w    = (const u_f32 *)(model_buf + off); off += (size_t)(D_MODEL * CONV_K) * 4u;
        L[l].conv_b    = (const u_f32 *)(model_buf + off); off += (size_t)D_MODEL * 4u;
        L[l].w_ab_w    = (const u_f32 *)(model_buf + off); off += (size_t)(2 * N_HEADS * D_MODEL) * 4u;
        L[l].w_ab_b    = (const u_f32 *)(model_buf + off); off += (size_t)(2 * N_HEADS) * 4u;
        for (int m = 0; m < 8; m++) {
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

WASM_EXPORT int32_t step_token(int32_t tok) {
    if (!model_ready || tok < 0 || tok >= V_SIZE) return -1;

    float x[D_MODEL], xn[D_MODEL], xm[D_MODEL];
    float q[D_MODEL], k[D_MODEL], v[D_MODEL], og[D_MODEL], y_dh[D_MODEL], y_o[D_MODEL];
    float ff_u[FFN_DIM], ff_v[FFN_DIM], ff_o[D_MODEL];

    load_emb_q8(tok, x);

    float sum_alpha = 0.0f, sum_beta = 0.0f, max_beta = 0.0f;

    for (int l = 0; l < N_LAYERS; l++) {
        rmsnorm(x, L[l].norm1, xn, D_MODEL);

        /* 1. Causal Depthwise Short Conv1D (K=4) */
        for (int d = 0; d < D_MODEL; d++) {
            float *cb = conv_buf[l][d];
            cb[0] = cb[1]; cb[1] = cb[2]; cb[2] = cb[3]; cb[3] = xn[d];
            const u_f32 *cw = L[l].conv_w + d * CONV_K;
            float c = L[l].conv_b[d] + cw[0]*cb[0] + cw[1]*cb[1] + cw[2]*cb[2] + cw[3]*cb[3];
            xm[d] = xn[d] + 0.5f * fast_siluf(c);
        }

        /* 2. Pure Adel-Delta-Householder Matrix-State Step (ZERO Attention!) */
        matvec_q4(L[l].sc[0], L[l].pk[0], xm, q,  D_MODEL, D_MODEL);
        matvec_q4(L[l].sc[1], L[l].pk[1], xm, k,  D_MODEL, D_MODEL);
        matvec_q4(L[l].sc[2], L[l].pk[2], xm, v,  D_MODEL, D_MODEL);
        matvec_q4(L[l].sc[3], L[l].pk[3], xm, og, D_MODEL, D_MODEL);

        for (int d = 0; d < D_MODEL; d++) {
            q[d]  = fast_siluf(q[d]);
            k[d]  = fast_siluf(k[d]);
            v[d]  = fast_siluf(v[d]);
            og[d] = fast_siluf(og[d]);
        }

        float ab[2 * N_HEADS];
        for (int r = 0; r < 2 * N_HEADS; r++) {
            const u_f32 *wr = L[l].w_ab_w + r * D_MODEL;
            float s = L[l].w_ab_b[r];
            for (int d = 0; d < D_MODEL; d++) s += wr[d] * xm[d];
            ab[r] = s;
        }

        float s_frob2 = 0.0f;
        for (int h = 0; h < N_HEADS; h++) {
            float *qh = q + h * HEAD_DIM;
            float *kh = k + h * HEAD_DIM;
            float *vh = v + h * HEAD_DIM;
            float *yh = y_dh + h * HEAD_DIM;

            /* Exact unit-sphere L2 norm for Cartan-Dieudonne reflection */
            float nq = 0.0f, nk = 0.0f;
            for (int d = 0; d < HEAD_DIM; d++) { nq += qh[d]*qh[d]; nk += kh[d]*kh[d]; }
            float iq = 1.0f / (__builtin_sqrtf(nq) + 1e-6f);
            float ik = 1.0f / (__builtin_sqrtf(nk) + 1e-6f);
            for (int d = 0; d < HEAD_DIM; d++) { qh[d] *= iq; kh[d] *= ik; }

            float alpha = fast_sigmoidf(ab[h]);
            float beta  = 2.0f * fast_sigmoidf(ab[N_HEADS + h]);
            sum_alpha += alpha;
            sum_beta  += beta;
            if (beta > max_beta) max_beta = beta;

            /* Exact Rank-1 Householder-Delta Matrix Update:
             *   S = alpha * S;  delta = beta * (v - S @ k);  S += delta @ k^T;  y = S @ q
             */
            for (int i = 0; i < HEAD_DIM; i++) {
                float *row = S_state[l][h][i];
                float sk = 0.0f;
                for (int j = 0; j < HEAD_DIM; j++) {
                    float val = row[j] * alpha;
                    row[j] = val;
                    sk += val * kh[j];
                }
                float dl = beta * (vh[i] - sk);
                float yi = 0.0f;
                for (int j = 0; j < HEAD_DIM; j++) {
                    float nv = row[j] + dl * kh[j];
                    row[j] = nv;
                    yi += nv * qh[j];
                    s_frob2 += nv * nv;
                }
                yh[i] = yi;
            }
            /* Per-head RMSNorm */
            rmsnorm(yh, L[l].head_norm, yh, HEAD_DIM);
        }

        if (l == 0) telemetry[1] = __builtin_sqrtf(s_frob2);
        else if (l == 3) telemetry[2] = __builtin_sqrtf(s_frob2);
        else if (l == 6) telemetry[3] = __builtin_sqrtf(s_frob2);
        else if (l == 9) telemetry[4] = __builtin_sqrtf(s_frob2);

        for (int d = 0; d < D_MODEL; d++) y_dh[d] *= og[d];
        matvec_q4(L[l].sc[4], L[l].pk[4], y_dh, y_o, D_MODEL, D_MODEL);
        for (int d = 0; d < D_MODEL; d++) x[d] += y_o[d];

        /* 3. SwiGLU FFN */
        rmsnorm(x, L[l].norm2, xn, D_MODEL);
        matvec_q4(L[l].sc[5], L[l].pk[5], xn, ff_u, FFN_DIM, D_MODEL);
        matvec_q4(L[l].sc[6], L[l].pk[6], xn, ff_v, FFN_DIM, D_MODEL);
        for (int d = 0; d < FFN_DIM; d++) ff_u[d] = fast_siluf(ff_u[d]) * ff_v[d];
        matvec_q4(L[l].sc[7], L[l].pk[7], ff_u, ff_o, D_MODEL, FFN_DIM);
        for (int d = 0; d < D_MODEL; d++) x[d] += ff_o[d];
    }

    rmsnorm(x, norm_f_ptr, xn, D_MODEL);
    lm_head_q8(xn, logits_buf);

    step_count++;
    last_tok = tok;
    if (tok >= 7) {
        recent_toks[recent_len % 96] = tok;
        recent_len++;
    }
    telemetry[0]  = (float)step_count;
    telemetry[5]  = sum_alpha / (float)(N_LAYERS * N_HEADS);
    telemetry[6]  = (float)(N_LAYERS * (N_HEADS * HEAD_DIM * HEAD_DIM * 4 + D_MODEL * CONV_K * 4));
    telemetry[9]  = sum_beta  / (float)(N_LAYERS * N_HEADS);
    telemetry[10] = max_beta;

    int32_t best_id = 8;
    float best_v = -1e30f;
    for (int v = 2; v < V_SIZE; v++) {
        if (v >= 4 && v <= 6) continue;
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

WASM_EXPORT int32_t sample_next(float temp, int32_t top_k, float top_p, float rep_penalty, uint32_t seed, int32_t allow_eos) {
    if (seed != 0u) prng_s = seed;
    if (temp < 0.05f) temp = 0.05f;
    if (top_k < 1) top_k = 1;
    if (top_k > 48) top_k = 48;
    if (top_p < 0.1f) top_p = 0.1f;
    if (top_p > 1.0f) top_p = 1.0f;

    float work[V_SIZE];
    float mx = -1e30f;
    int n_rec = recent_len < 96 ? recent_len : 96;

    for (int v = 0; v < V_SIZE; v++) {
        float lg = logits_buf[v];
        if (v == 0 || v == 1 || (v >= 4 && v <= 6) || (!allow_eos && v == 2) ||
            (v == 7 && last_tok == 7) || (v == 3 && last_tok == 3)) {
            lg = -1e20f;
        } else if (rep_penalty > 1.0f && v >= 7) {
            int hits = 0;
            for (int r = 0; r < n_rec; r++) if (recent_toks[r] == v) hits++;
            if (hits > 0) {
                float pen = rep_penalty + 0.03f * (float)(hits > 5 ? 5 : hits - 1);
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
    telemetry[7] = top5_probs[0];
    telemetry[8] = ent;

    float u = randu_w() * sub_sum;
    float acc = 0.0f;
    for (int k = 0; k < eff_k; k++) {
        acc += p_sub[k];
        if (u <= acc) return tk_id[k];
    }
    return tk_id[0];
}

WASM_EXPORT float bench_tokens(int32_t n_toks) {
    if (!model_ready || n_toks <= 0) return 0.0f;
    reset_state();
    int32_t cur = 1;
    for (int32_t i = 0; i < n_toks; i++) {
        cur = step_token(cur);
        if (cur < 8) cur = 8 + (i & 63);
    }
    return logits_buf[8];
}
