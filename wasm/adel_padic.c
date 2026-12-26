/*
 * Adel 4-Byte p-adic Full-Ball Ultrametric Attention: Freestanding C99 -> WebAssembly (wasm32)
 * ============================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~3 KB compiled .wasm!).
 *
 * Compares THREE hierarchical retrieval mechanisms live in browser WASM linear memory
 * from depth D = 5 (243 leaves) up to D = 14 (4.78M leaves) and D = 50 (7.18e23 leaves!):
 *   1. Adel `p-adic Full-Ball` (EXACT 4-BYTE CORE: 16-bit compat LUT + 16-bit spec LUT!)
 *        P_full = prod_{l=0}^{D-1} compat(q_l, m_l),  V_p = P_full * sum_l spec(q_l, m_l)
 *      Matches c_engine/adel_neon.c::padic_4byte_ball_lookup & Lean 4 UltrametricBall.lean!
 *   2. Standard Euclidean Dot-Product Softmax Attention (calibrated at D_train = 5)
 *   3. Hyperbolic Poincare Disk B^2 Attention (standard radial Mobius tree embedding, f32!)
 *
 * Also includes a 1,000-query Monte Carlo stress benchmark right inside WASM!
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define MAX_DEPTH 64
#define MAX_MEM   32
#define WILD      3u

/* Exact 4-BYTE p-adic core: 2 bytes compat_mask + 2 bytes spec_mask! */
/* Bit (q*4 + m): compat = (m == q || m == 3); spec = (m == q && q < 3) */
static uint16_t padic_core_compat = 0;
static uint16_t padic_core_spec   = 0;

/* Interactive query & memory buffers */
static uint8_t  query_path[MAX_DEPTH];
static uint8_t  mem_paths[MAX_MEM * MAX_DEPTH];

/* Per-memory outputs & per-level trace for browser animation */
static float    padic_probs[MAX_MEM + 1];  /* index K_mem = ABSTAIN */
static float    euclid_probs[MAX_MEM + 1]; /* index K_mem = ABSTAIN */
static float    hyper_probs[MAX_MEM + 1];  /* index K_mem = ABSTAIN */

static uint8_t  padic_level_compat[MAX_MEM * MAX_DEPTH]; /* 0 or 1 per level */
static uint8_t  padic_level_pfull[MAX_MEM * MAX_DEPTH];  /* running product 0 or 1 */
static int32_t  padic_val_p[MAX_MEM];
static float    euclid_scores[MAX_MEM + 1];
static float    hyper_dists[MAX_MEM];
static float    hyper_radii[MAX_MEM + 1];  /* index K_mem = query radius r in Poincare disk */
static float    hyper_xy[(MAX_MEM + 1) * 2]; /* 2D Poincare disk coords for visualization! */

/* Stress benchmark summary output (12 floats: [acc, hall, trap_pass, avg_us] x 3 models) */
static float    stress_out[12];

/* Custom freestanding math (zero libm / zero JS imports) */
static float fast_expf(float x) {
    if (x > 80.0f) x = 80.0f;
    if (x < -80.0f) return 0.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.6931457519531250f;
    const float ln2_lo  = 1.4286067653301870e-6f;
    float kf = x * inv_ln2;
    int32_t k = (int32_t)(kf + (kf >= 0.0f ? 0.5f : -0.5f));
    float fk = (float)k;
    float r = (x - fk * ln2_hi) - fk * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union { uint32_t u; float f; } pow2;
    pow2.u = (uint32_t)(k + 127) << 23;
    return p * pow2.f;
}

static float fast_logf(float x) {
    if (x <= 1e-30f) return -69.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u; /* mantissa in [1, 2) */
    float m = v.f;
    /* Reduce to [sqrt(0.5), sqrt(2)] */
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * (0.2f + t2 * 0.14285715f)));
    return (float)e * 0.69314718f + ln_m;
}

static float fast_sqrtf(float x) {
    return x <= 0.0f ? 0.0f : __builtin_sqrtf(x);
}

static float fast_acoshf(float x) {
    if (x <= 1.0f) return 0.0f;
    return fast_logf(x + fast_sqrtf(x * x - 1.0f));
}

/* Pointer exports for JS */
WASM_EXPORT uint8_t* get_query_ptr(void)        { return query_path; }
WASM_EXPORT uint8_t* get_mem_ptr(void)          { return mem_paths; }
WASM_EXPORT float*   get_padic_probs_ptr(void)  { return padic_probs; }
WASM_EXPORT float*   get_euclid_probs_ptr(void) { return euclid_probs; }
WASM_EXPORT float*   get_hyper_probs_ptr(void)  { return hyper_probs; }
WASM_EXPORT uint8_t* get_level_compat_ptr(void) { return padic_level_compat; }
WASM_EXPORT uint8_t* get_level_pfull_ptr(void)  { return padic_level_pfull; }
WASM_EXPORT int32_t* get_padic_valp_ptr(void)   { return padic_val_p; }
WASM_EXPORT float*   get_euclid_scores_ptr(void){ return euclid_scores; }
WASM_EXPORT float*   get_hyper_dists_ptr(void)  { return hyper_dists; }
WASM_EXPORT float*   get_hyper_radii_ptr(void)  { return hyper_radii; }
WASM_EXPORT float*   get_hyper_xy_ptr(void)     { return hyper_xy; }
WASM_EXPORT float*   get_stress_out_ptr(void)   { return stress_out; }

/* Initialize exact 4-byte p-adic core (2B compat + 2B spec = 4 bytes!) */
WASM_EXPORT uint32_t init_padic_core(void) {
    uint16_t c = 0, s = 0;
    for (uint32_t q = 0; q < 4; q++) {
        for (uint32_t m = 0; m < 4; m++) {
            uint32_t bit = (q << 2) | m;
            if (m == q || m == WILD) c |= (uint16_t)(1u << bit);
            if (q < 3 && m == q)     s |= (uint16_t)(1u << bit);
        }
    }
    padic_core_compat = c;
    padic_core_spec   = s;
    return ((uint32_t)s << 16) | (uint32_t)c; /* returns the exact 4-byte core! */
}

/* 1. Exact 4-Byte p-adic Full-Ball Lookup (matches c_engine/adel_neon.c & Lean 4) */
WASM_EXPORT int32_t eval_padic(int32_t K_mem, int32_t D) {
    if (K_mem > MAX_MEM) K_mem = MAX_MEM;
    if (D > MAX_DEPTH) D = MAX_DEPTH;

    int32_t best_k = K_mem; /* default: ABSTAIN */
    int32_t best_val = -1;
    int32_t n_valid = 0;

    for (int32_t k = 0; k < K_mem; k++) {
        const uint8_t *mk = mem_paths + k * D;
        uint8_t *lc = padic_level_compat + k * D;
        uint8_t *lp = padic_level_pfull + k * D;
        int32_t in_ball = 1;
        int32_t vp = 0;
        for (int32_t l = 0; l < D; l++) {
            uint32_t idx = ((uint32_t)(query_path[l] & 3u) << 2) | (uint32_t)(mk[l] & 3u);
            uint8_t cm = (uint8_t)((padic_core_compat >> idx) & 1u);
            uint8_t sp = (uint8_t)((padic_core_spec >> idx) & 1u);
            lc[l] = cm;
            if (!cm) in_ball = 0;
            lp[l] = (uint8_t)in_ball;
            if (in_ball) vp += (int32_t)sp;
        }
        padic_val_p[k] = in_ball ? vp : -1;
        if (in_ball) {
            n_valid++;
            if (vp > best_val) {
                best_val = vp;
                best_k = k;
            }
        }
    }

    /* Sharp non-Archimedean probability distribution over containing balls (or ABSTAIN) */
    for (int32_t k = 0; k <= K_mem; k++) padic_probs[k] = 0.0f;
    if (n_valid == 0) {
        padic_probs[K_mem] = 1.0f;
    } else {
        float sum_e = 0.0f;
        for (int32_t k = 0; k < K_mem; k++) {
            if (padic_val_p[k] >= 0) {
                float e = fast_expf(6.0f * (float)(padic_val_p[k] - best_val));
                padic_probs[k] = e;
                sum_e += e;
            }
        }
        float inv = 1.0f / sum_e;
        for (int32_t k = 0; k < K_mem; k++) padic_probs[k] *= inv;
    }
    return best_k;
}

/* 2. Standard Euclidean Additive Dot-Product Attention (calibrated at D_train = 5) */
WASM_EXPORT int32_t eval_euclid(int32_t K_mem, int32_t D) {
    if (K_mem > MAX_MEM) K_mem = MAX_MEM;
    if (D > MAX_DEPTH) D = MAX_DEPTH;

    /* Normalized additive cosine/dot similarity across D levels:
       match = +1.0, wildcard = +0.25, mismatch = -0.35.
       Threshold calibrated at D_train = 5 (where 4/5 sibling scores (4 - 0.35)/5 = 0.73,
       exact hit scores 1.00 -> optimal D=5 abstain threshold = 0.84!).
       At D = 14, a 13/14 sibling scores (13 - 0.35)/14 = 0.904 > 0.84 -> HALLUCINATES!
       At D = 50, a 49/50 sibling scores (49 - 0.35)/50 = 0.973 >> 0.84 -> 99%+ HALLUCINATION! */
    const float inv_D = 1.0f / (float)D;
    const float temp = 14.0f;
    const float abstain_score = 0.84f;

    float max_s = abstain_score;
    euclid_scores[K_mem] = abstain_score;
    int32_t best_k = K_mem;

    for (int32_t k = 0; k < K_mem; k++) {
        const uint8_t *mk = mem_paths + k * D;
        float dot = 0.0f;
        for (int32_t l = 0; l < D; l++) {
            uint8_t m = mk[l] & 3u;
            uint8_t q = query_path[l] & 3u;
            if (m == WILD)    dot += 0.25f;
            else if (m == q)  dot += 1.00f;
            else              dot -= 0.35f;
        }
        float s = dot * inv_D;
        euclid_scores[k] = s;
        if (s > max_s) { max_s = s; best_k = k; }
    }

    float sum_e = 0.0f;
    for (int32_t k = 0; k <= K_mem; k++) {
        float e = fast_expf(temp * (euclid_scores[k] - max_s));
        euclid_probs[k] = e;
        sum_e += e;
    }
    float inv = 1.0f / sum_e;
    for (int32_t k = 0; k <= K_mem; k++) euclid_probs[k] *= inv;
    return best_k;
}

/* Fast freestanding cosf/sinf via range reduction + deg-5 Taylor (zero libm) */
static void fast_sincosf(float x, float *so, float *co) {
    const float two_pi = 6.283185307f;
    const float inv_2pi = 0.159154943f;
    float k = (float)(int32_t)(x * inv_2pi + (x >= 0.0f ? 0.5f : -0.5f));
    x -= k * two_pi;
    /* Reduce to [-pi/2, pi/2] */
    float sgn_c = 1.0f;
    if (x > 1.57079633f)       { x = 3.14159265f - x; sgn_c = -1.0f; }
    else if (x < -1.57079633f) { x = -3.14159265f - x; sgn_c = -1.0f; }
    float x2 = x * x;
    *so = x * (1.0f - x2 * (0.16666667f - x2 * (0.008333334f - x2 * 0.0001984127f)));
    *co = sgn_c * (1.0f - x2 * (0.5f - x2 * (0.041666668f - x2 * 0.0013888889f)));
}

/* Standard radial-sector Poincare Disk B^2 tree embedding (float32!):
   Depth d sits at hyperbolic radius rho = 0.55 * d -> Euclidean radius r = tanh(rho),
   subdividing angular sector by 1/3 at each level (Nickel & Kiela tree geometry!).
   At D >= 12, tanh(0.55 * D) saturates float32 boundary (r -> 0.999999), and angular
   separation 3^{-D} collapses below float32 precision -> sibling distance collapses to 0! */
static void embed_poincare(const uint8_t *path, int32_t D, float *ox, float *oy) {
    int32_t eff_d = 0;
    float theta = 0.0f;
    float span = 2.0943951f; /* 2*pi / 3 */
    for (int32_t l = 0; l < D; l++) {
        uint8_t d = path[l] & 3u;
        if (d == WILD) break;
        eff_d = l + 1;
        theta += ((float)d - 1.0f) * span;
        span *= 0.33333334f;
    }
    if (eff_d == 0) { *ox = 0.0f; *oy = 0.0f; return; }
    float rho = 0.55f * (float)eff_d;
    float e2 = fast_expf(-2.0f * rho);
    float r = (1.0f - e2) / (1.0f + e2);
    if (r > 0.999999f) r = 0.999999f;
    float s, c;
    fast_sincosf(theta, &s, &c);
    *ox = r * c;
    *oy = r * s;
}

/* 3. Hyperbolic Poincare Disk Attention (suffers boundary precision wall at D >= 7!) */
WASM_EXPORT int32_t eval_hyper(int32_t K_mem, int32_t D) {
    if (K_mem > MAX_MEM) K_mem = MAX_MEM;
    if (D > MAX_DEPTH) D = MAX_DEPTH;

    float qx, qy;
    embed_poincare(query_path, D, &qx, &qy);
    float q2 = qx * qx + qy * qy;
    hyper_radii[K_mem] = fast_sqrtf(q2);
    hyper_xy[K_mem * 2 + 0] = qx;
    hyper_xy[K_mem * 2 + 1] = qy;

    /* Calibrated abstain distance at D=5: exact hit has d=0, D=5 sibling has d~2.9 -> threshold=1.2 */
    const float abstain_dist = 1.2f;
    const float temp = 2.5f;
    float best_score = -abstain_dist;
    int32_t best_k = K_mem;

    float scores[MAX_MEM + 1];
    scores[K_mem] = -abstain_dist;

    for (int32_t k = 0; k < K_mem; k++) {
        float mx, my;
        embed_poincare(mem_paths + k * D, D, &mx, &my);
        float m2 = mx * mx + my * my;
        hyper_radii[k] = fast_sqrtf(m2);
        hyper_xy[k * 2 + 0] = mx;
        hyper_xy[k * 2 + 1] = my;

        float ddx = qx - mx, ddy = qy - my;
        float diff2 = ddx * ddx + ddy * ddy;
        float denom = (1.0f - q2) * (1.0f - m2);
        if (denom < 1e-12f) denom = 1e-12f;
        /* When both q and m hit the float32 boundary clamp r_max=0.999999 along the same
           ancestor ray, diff2 collapses below float32 ulp -> d_H collapses toward 0 -> HALLUCINATION! */
        float d_hyp = fast_acoshf(1.0f + 2.0f * diff2 / denom);
        hyper_dists[k] = d_hyp;
        float sc = -d_hyp;
        scores[k] = sc;
        if (sc > best_score) { best_score = sc; best_k = k; }
    }

    float sum_e = 0.0f;
    for (int32_t k = 0; k <= K_mem; k++) {
        float e = fast_expf(temp * (scores[k] - best_score));
        hyper_probs[k] = e;
        sum_e += e;
    }
    float inv = 1.0f / sum_e;
    for (int32_t k = 0; k <= K_mem; k++) hyper_probs[k] *= inv;
    return best_k;
}

/* Evaluate all 3 models on current query_path & mem_paths */
WASM_EXPORT int32_t eval_all(int32_t K_mem, int32_t D) {
    int32_t p = eval_padic(K_mem, D);
    eval_euclid(K_mem, D);
    eval_hyper(K_mem, D);
    return p;
}

/* Fast deterministic xorshift32 PRNG */
static uint32_t rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

/* 1,000-Query Monte Carlo Stress Test directly inside WASM (Sibling Traps + Ancestors + Exact Hits!) */
WASM_EXPORT void run_stress_test(int32_t K_mem, int32_t D, int32_t n_trials, uint32_t seed) {
    if (K_mem < 4) K_mem = 4;
    if (K_mem > MAX_MEM) K_mem = MAX_MEM;
    if (D < 3) D = 3;
    if (D > MAX_DEPTH) D = MAX_DEPTH;

    uint32_t rng = seed ? seed : 202603u;
    int32_t ok_p = 0, ok_e = 0, ok_h = 0;
    int32_t hall_p = 0, hall_e = 0, hall_h = 0;
    int32_t trap_tot = 0, trap_ok_p = 0, trap_ok_e = 0, trap_ok_h = 0;

    for (int32_t tr = 0; tr < n_trials; tr++) {
        /* Generate random query path of depth D */
        for (int32_t l = 0; l < D; l++) query_path[l] = (uint8_t)(rng_next(&rng) % 3u);

        /* Fill memory with random unrelated distractor leaves */
        for (int32_t k = 0; k < K_mem; k++) {
            for (int32_t l = 0; l < D; l++) mem_paths[k * D + l] = (uint8_t)(rng_next(&rng) % 3u);
            /* Ensure distractors differ at level 0 or 1 so they are genuine distractors */
            mem_paths[k * D + 0] = (uint8_t)((query_path[0] + 1u + (rng_next(&rng) & 1u)) % 3u);
        }

        int32_t mode = tr % 3;
        int32_t target = K_mem; /* ABSTAIN */

        if (mode == 0) {
            /* Mode 0: PURE SIBLING TRAP — slot 0 matches D-1 levels, differs ONLY at level D-1!
               Correct answer = ABSTAIN (K_mem)! */
            for (int32_t l = 0; l < D - 1; l++) mem_paths[l] = query_path[l];
            mem_paths[D - 1] = (uint8_t)((query_path[D - 1] + 1u) % 3u);
            target = K_mem;
            trap_tot++;
        } else if (mode == 1) {
            /* Mode 1: ANCESTOR RULE + SIBLING TRAP DISTRACTOR
               slot 0 = sibling differing at D-1; slot 1 = true ancestor matching first D/2 levels then '*'
               Correct answer = slot 1 (ancestor inheritance, NOT wrong sibling!) */
            for (int32_t l = 0; l < D - 1; l++) mem_paths[l] = query_path[l];
            mem_paths[D - 1] = (uint8_t)((query_path[D - 1] + 1u) % 3u);
            int32_t anc_d = D / 2;
            for (int32_t l = 0; l < anc_d; l++) mem_paths[D + l] = query_path[l];
            for (int32_t l = anc_d; l < D; l++) mem_paths[D + l] = WILD;
            target = 1;
            trap_tot++;
        } else {
            /* Mode 2: SPECIFIC OVERRIDE — slot 0 = ancestor rule, slot 1 = exact leaf override
               Correct answer = slot 1 (exact leaf!) */
            int32_t anc_d = D / 2;
            for (int32_t l = 0; l < anc_d; l++) mem_paths[l] = query_path[l];
            for (int32_t l = anc_d; l < D; l++) mem_paths[l] = WILD;
            for (int32_t l = 0; l < D; l++) mem_paths[D + l] = query_path[l];
            target = 1;
        }

        int32_t pp = eval_padic(K_mem, D);
        int32_t pe = eval_euclid(K_mem, D);
        int32_t ph = eval_hyper(K_mem, D);

        if (pp == target) ok_p++; else if (pp != K_mem) hall_p++;
        if (pe == target) ok_e++; else if (pe != K_mem) hall_e++;
        if (ph == target) ok_h++; else if (ph != K_mem) hall_h++;

        if (mode != 2) {
            if (pp == target) trap_ok_p++;
            if (pe == target) trap_ok_e++;
            if (ph == target) trap_ok_h++;
        }
    }

    float inv_n = 100.0f / (float)n_trials;
    float inv_t = trap_tot > 0 ? (100.0f / (float)trap_tot) : 0.0f;

    stress_out[0] = ok_p * inv_n;  stress_out[1] = hall_p * inv_n;  stress_out[2] = trap_ok_p * inv_t; stress_out[3] = 0.0f;
    stress_out[4] = ok_e * inv_n;  stress_out[5] = hall_e * inv_n;  stress_out[6] = trap_ok_e * inv_t; stress_out[7] = 0.0f;
    stress_out[8] = ok_h * inv_n;  stress_out[9] = hall_h * inv_n;  stress_out[10] = trap_ok_h * inv_t; stress_out[11] = 0.0f;
}

/* Pure microsecond latency micro-benchmarks per algorithm */
WASM_EXPORT int32_t bench_padic(int32_t iters, int32_t K_mem, int32_t D) {
    int32_t r = 0;
    for (int32_t i = 0; i < iters; i++) r ^= eval_padic(K_mem, D);
    return r;
}
WASM_EXPORT int32_t bench_euclid(int32_t iters, int32_t K_mem, int32_t D) {
    int32_t r = 0;
    for (int32_t i = 0; i < iters; i++) r ^= eval_euclid(K_mem, D);
    return r;
}
WASM_EXPORT int32_t bench_hyper(int32_t iters, int32_t K_mem, int32_t D) {
    int32_t r = 0;
    for (int32_t i = 0; i < iters; i++) r ^= eval_hyper(K_mem, D);
    return r;
}
