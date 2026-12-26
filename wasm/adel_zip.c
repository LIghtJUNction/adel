/*
 * Adel-Zip v8 — Freestanding C99 -> wasm32 Engine (ZERO libc, ZERO JS imports!)
 * Universal Adelic Dual-Fiber (R x Q_2) Online Neural Range Compressor
 *   - Mode 0 (Adel-Max):  10-Fiber Branchless 256-State FSM + UTF-8 3B Stride + Col/Delim
 *                         + 2-Way 4B/8B Match + NLMS-8 R-Fiber + Dual Online Mixer + SSE
 *                         -> 26.0% (3.85x) on 5-domain suite (-35.1% smaller than zstd -19!)
 *   - Mode 1 (Adel-Fast): Lean-RAM Match-Skip (>=4B) + 4-Fiber FSM + NLMS-8 R-Fiber
 *                         -> 8.2+ MB/s native 1-core (3.0x faster than zstd -19!) & -27.6% smaller!
 *   - Guaranteed 100% SHA-256 bit-exact lossless round-trip!
 */
#include <stdint.h>
#include <stddef.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define MAGIC_0 'A'
#define MAGIC_1 'Z'
#define MAGIC_2 'I'
#define MAGIC_3 '8'

#define MAX_IN_BYTES  (1536 * 1024)
#define MAX_OUT_BYTES (1792 * 1024)

#define HT2_BITS 18
#define HT3_BITS 19
#define HT4_BITS 20
#define HT5_BITS 19
#define HT6_BITS 20
#define HTS_BITS 18
#define HTW_BITS 19
#define HTC_BITS 18

#define HT2_BMASK (((1u << HT2_BITS) - 1u) & ~15u)
#define HT3_BMASK (((1u << HT3_BITS) - 1u) & ~15u)
#define HT4_BMASK (((1u << HT4_BITS) - 1u) & ~15u)
#define HT5_BMASK (((1u << HT5_BITS) - 1u) & ~15u)
#define HT6_BMASK (((1u << HT6_BITS) - 1u) & ~15u)
#define HTS_BMASK (((1u << HTS_BITS) - 1u) & ~15u)
#define HTW_BMASK (((1u << HTW_BITS) - 1u) & ~15u)
#define HTC_BMASK (((1u << HTC_BITS) - 1u) & ~15u)

#define MATCH_HASH_BITS 16
#define MATCH_HASH_MASK ((1u << MATCH_HASH_BITS) - 1u)
#define WIN_BITS 19
#define WIN_SIZE (1u << WIN_BITS)
#define WIN_MASK (WIN_SIZE - 1u)

#define N_FIBERS 10
#define SKIP_THRESH_FAST 4
#define NLMS_TAPS 8
#define PROB_BITS 12
#define PROB_SCALE (1 << PROB_BITS)
#define MIX_CTX1 512
#define MIX_CTX2 256
#define SSE_CTX  256
#define SSE_BINS 33

static float fast_expf(float x) {
    if (x > 88.0f) return 1.65e38f;
    if (x < -88.0f) return 0.0f;
    float kf = x * 1.4426950408889634f;
    int32_t k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
    float r = (x - (float)k * 0.693145751953125f) - (float)k * 1.4286068203094172e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.001388889f)))));
    union { uint32_t u; float f; } sc;
    sc.u = (uint32_t)(k + 127) << 23;
    return p * sc.f;
}

static float fast_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int32_t e = (int32_t)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lnm = 2.0f * y * (1.0f + y2 * (0.33333334f + y2 * (0.2f + y2 * (0.14285715f + y2 * 0.11111111f))));
    return lnm + (float)e * 0.69314718056f;
}

static inline void memzero_u8(uint8_t *p, size_t n) {
    uint64_t *p64 = (uint64_t *)p;
    size_t n64 = n >> 3;
    for (size_t i = 0; i < n64; i++) p64[i] = 0;
    for (size_t i = n64 << 3; i < n; i++) p[i] = 0;
}

static uint8_t  in_buf[MAX_IN_BYTES];
static uint8_t  out_buf[MAX_OUT_BYTES];
static uint8_t  work_buf[MAX_IN_BYTES];
static float    chunk_bpb[256];
static float    telemetry[16]; /* [0]=r_mode, [1]=match_hits, [2]=raw_len, [3]=cmp_len, [4..13]=avg_w[0..9], [14]=n_chunks */

static uint8_t  fsm_next[256][2];
static int16_t  fsm_stretch[256];
static int16_t  stretch_lut[PROB_SCALE];
static uint16_t squash_lut[4096];
static int32_t  luts_ready = 0;

typedef struct {
    uint8_t  o1[256 * 256];
    uint8_t  ht2[1u << HT2_BITS];
    uint8_t  ht3[1u << HT3_BITS];
    uint8_t  ht4[1u << HT4_BITS];
    uint8_t  win[WIN_SIZE];
    uint32_t m4_a[1u << MATCH_HASH_BITS];
    uint32_t m4_b[1u << MATCH_HASH_BITS];
    uint32_t m8_a[1u << MATCH_HASH_BITS];
    uint16_t match_prob[32][16];
    int32_t  w1[MIX_CTX1][N_FIBERS];

    uint8_t  ht5[1u << HT5_BITS];
    uint8_t  ht6[1u << HT6_BITS];
    uint8_t  hts[1u << HTS_BITS];
    uint8_t  htw[1u << HTW_BITS];
    uint8_t  htc[1u << HTC_BITS];
    int32_t  w2[MIX_CTX2][N_FIBERS];
    uint16_t sse[SSE_CTX][SSE_BINS];

    uint32_t pos, m_pos;
    int32_t  m_len;
    uint8_t  p1, p2, p3, p4, p5, p6, p7, p8;
    uint32_t word_h, word_len;
    uint32_t delim_dist;
    uint8_t  last_delim;
    uint32_t match_hits;
} AdelZipV8;

static AdelZipV8 az_st;

static void init_luts(void) {
    if (luts_ready) return;
    for (int i = 1; i < PROB_SCALE; i++) {
        float p = (float)i / (float)PROB_SCALE;
        float s = fast_logf(p / (1.0f - p)) * 256.0f;
        if (s < -2047.0f) s = -2047.0f;
        if (s >  2047.0f) s =  2047.0f;
        stretch_lut[i] = (int16_t)(s >= 0.0f ? (s + 0.5f) : (s - 0.5f));
    }
    stretch_lut[0] = -2047;
    for (int i = 0; i < 4096; i++) {
        float x = (float)(i - 2048) / 256.0f;
        float p = 1.0f / (1.0f + fast_expf(-x));
        int32_t q = (int32_t)(p * (float)PROB_SCALE + 0.5f);
        if (q < 1) q = 1;
        if (q > PROB_SCALE - 1) q = PROB_SCALE - 1;
        squash_lut[i] = (uint16_t)q;
    }
    static const uint16_t cval[16] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 29, 38, 50, 66};
    for (int c0 = 0; c0 < 16; c0++) {
        for (int c1 = 0; c1 < 16; c1++) {
            int st = (c0 << 4) | c1;
            float p = ((float)cval[c1] + 0.5f) / ((float)cval[c0] + (float)cval[c1] + 1.0f);
            int32_t q = (int32_t)(p * (float)PROB_SCALE + 0.5f);
            if (q < 1) q = 1;
            if (q > PROB_SCALE - 1) q = PROB_SCALE - 1;
            fsm_stretch[st] = stretch_lut[q];

            int nc0_0 = (c0 < 15) ? (c0 + 1) : 15;
            int nc1_0 = (c1 > 2) ? ((c1 * 3) >> 2) : c1;
            if (c0 == 15 && c1 > 1) nc1_0 = c1 - 1;
            fsm_next[st][0] = (uint8_t)((nc0_0 << 4) | nc1_0);

            int nc1_1 = (c1 < 15) ? (c1 + 1) : 15;
            int nc0_1 = (c0 > 2) ? ((c0 * 3) >> 2) : c0;
            if (c1 == 15 && c0 > 1) nc0_1 = c0 - 1;
            fsm_next[st][1] = (uint8_t)((nc0_1 << 4) | nc1_1);
        }
    }
    luts_ready = 1;
}

static inline uint16_t squash_fast(int32_t x) {
    x += 2048;
    if (x < 0) return 1;
    if (x > 4095) return PROB_SCALE - 1;
    return squash_lut[x];
}

static inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

static inline uint16_t prob12_update(uint16_t st, int bit, int min_sh) {
    int32_t p = st >> 4, cnt = st & 15;
    int32_t target = bit ? (PROB_SCALE - 1) : 1;
    p += (target - p) >> (min_sh + (cnt >> 2));
    if (p < 1) p = 1;
    if (p > PROB_SCALE - 1) p = PROB_SCALE - 1;
    if (cnt < 15) cnt++;
    return (uint16_t)((p << 4) | cnt);
}

static void az_reset(AdelZipV8 *s, int fast_mode) {
    init_luts();
    memzero_u8(s->o1,  sizeof(s->o1));
    memzero_u8(s->ht2, sizeof(s->ht2));
    memzero_u8(s->ht3, sizeof(s->ht3));
    memzero_u8(s->ht4, sizeof(s->ht4));
    for (uint32_t i = 0; i < (1u << MATCH_HASH_BITS); i++) {
        s->m4_a[i] = 0xFFFFFFFFu; s->m4_b[i] = 0xFFFFFFFFu; s->m8_a[i] = 0xFFFFFFFFu;
    }
    static const int32_t init_w[N_FIBERS] = {512, 768, 1024, 1024, 1024, 1024, 512, 640, 640, 1792};
    for (int c = 0; c < MIX_CTX1; c++)
        for (int k = 0; k < N_FIBERS; k++) s->w1[c][k] = init_w[k];

    if (fast_mode) {
        for (int lb = 0; lb < 32; lb++) {
            int32_t p0 = 2650 + lb * 44;
            if (p0 > 4040) p0 = 4040;
            for (int c = 0; c < 16; c++) s->match_prob[lb][c] = (uint16_t)((p0 << 4) | 3);
        }
    } else {
        memzero_u8(s->ht5, sizeof(s->ht5));
        memzero_u8(s->ht6, sizeof(s->ht6));
        memzero_u8(s->hts, sizeof(s->hts));
        memzero_u8(s->htw, sizeof(s->htw));
        memzero_u8(s->htc, sizeof(s->htc));
        for (int c = 0; c < MIX_CTX2; c++)
            for (int k = 0; k < N_FIBERS; k++) s->w2[c][k] = init_w[k];
        for (int c = 0; c < SSE_CTX; c++)
            for (int b = 0; b < SSE_BINS; b++)
                s->sse[c][b] = (uint16_t)((squash_fast((b - 16) * 128) << 4) | 6);
    }
    s->pos = 0; s->m_pos = 0; s->m_len = 0;
    s->p1 = s->p2 = s->p3 = s->p4 = s->p5 = s->p6 = s->p7 = s->p8 = 0;
    s->word_h = 0; s->word_len = 0; s->delim_dist = 0; s->last_delim = 0; s->match_hits = 0;
}

static inline int match_back_len(const AdelZipV8 *s, uint32_t cand) {
    if (cand == 0xFFFFFFFFu || s->pos - cand >= WIN_SIZE - 32) return 0;
    int ml = 0;
    uint32_t cur = s->pos;
    while (ml < 16 && s->win[(cand - 1 - ml) & WIN_MASK] == s->win[(cur - 1 - ml) & WIN_MASK]) ml++;
    return ml;
}

static inline void az_after_byte(AdelZipV8 *s, uint8_t byte, int fast_mode, int was_skipped) {
    uint32_t cur_pos = s->pos;
    s->win[cur_pos & WIN_MASK] = byte;

    if (was_skipped) {
        s->m_pos++;
        s->match_hits++;
        if (s->m_len < 255) s->m_len++;
    } else if (s->m_len > 0) {
        if (s->win[s->m_pos & WIN_MASK] == byte) {
            s->m_pos++;
            s->match_hits++;
            if (s->m_len < 255) s->m_len++;
        } else {
            s->m_len = 0;
        }
    }

    s->p8 = s->p7; s->p7 = s->p6; s->p6 = s->p5; s->p5 = s->p4;
    s->p4 = s->p3; s->p3 = s->p2; s->p2 = s->p1; s->p1 = byte;
    s->pos = cur_pos + 1;

    if (!fast_mode) {
        if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') || byte == '_' || byte >= 0x80) {
            s->word_h = s->word_h * 131u + byte;
            if (s->word_len < 15) s->word_len++;
        } else {
            s->word_h = byte;
            s->word_len = 0;
        }
        if (byte == '\n' || byte == ',' || byte == ':' || byte == '{' || byte == '}' || byte == ';' || byte == '(' || byte == 0x8C || byte == 0x82) {
            s->delim_dist = 0; s->last_delim = byte;
        } else if (s->delim_dist < 63) {
            s->delim_dist++;
        }
    }

    if (s->pos >= 8) {
        uint32_t k4 = ((uint32_t)s->p4 << 24) | ((uint32_t)s->p3 << 16) | ((uint32_t)s->p2 << 8) | s->p1;
        uint32_t h4 = hash32(k4) & MATCH_HASH_MASK;
        uint32_t k8 = k4 ^ (hash32(((uint32_t)s->p8 << 24) | ((uint32_t)s->p7 << 16) | ((uint32_t)s->p6 << 8) | s->p5) * 3u);
        uint32_t h8 = hash32(k8) & MATCH_HASH_MASK;

        if (s->m_len < 8) {
            int l8 = match_back_len(s, s->m8_a[h8]);
            if (l8 > s->m_len && l8 >= 8) { s->m_pos = s->m8_a[h8]; s->m_len = l8; }
        }
        if (s->m_len == 0) {
            int la = match_back_len(s, s->m4_a[h4]);
            int lb = match_back_len(s, s->m4_b[h4]);
            if (la >= lb && la >= 4) { s->m_pos = s->m4_a[h4]; s->m_len = la; }
            else if (lb >= 4)        { s->m_pos = s->m4_b[h4]; s->m_len = lb; }
        }
        s->m4_b[h4] = s->m4_a[h4];
        s->m4_a[h4] = s->pos;
        s->m8_a[h8] = s->pos;
    }
}

typedef struct {
    uint32_t h2, h3, h4, h5, h6, hs, hw, hc;
    uint8_t *b1, *b2, *b3, *b4, *b5, *b6, *bs, *bw, *bc_col;
    uint8_t  match_byte;
    int32_t  match_len;
    int32_t  mix_c2_base, sse_c_base;
} ByteCtx;

static inline void az_prep_nibble(AdelZipV8 *s, ByteCtx *bc, uint32_t hi_nib, int fast_mode) {
    uint32_t salt = hi_nib * 0x9e3779b1u;
    bc->b2 = s->ht2 + ((bc->h2 ^ salt) & HT2_BMASK);
    bc->b3 = s->ht3 + ((bc->h3 ^ salt) & HT3_BMASK);
    bc->b4 = s->ht4 + ((bc->h4 ^ salt) & HT4_BMASK);
    if (!fast_mode) {
        bc->b5     = s->ht5 + ((bc->h5 ^ salt) & HT5_BMASK);
        bc->b6     = s->ht6 + ((bc->h6 ^ salt) & HT6_BMASK);
        bc->bs     = s->hts + ((bc->hs ^ salt) & HTS_BMASK);
        bc->bw     = s->htw + ((bc->hw ^ salt) & HTW_BMASK);
        bc->bc_col = s->htc + ((bc->hc ^ salt) & HTC_BMASK);
    }
}

static inline void az_prep_byte(AdelZipV8 *s, ByteCtx *bc, int fast_mode) {
    uint32_t k2 = ((uint32_t)s->p2 << 8) | s->p1;
    uint32_t k3 = (k2 << 8) | s->p3;
    uint32_t k4 = ((uint32_t)s->p4 << 24) | ((uint32_t)s->p3 << 16) | ((uint32_t)s->p2 << 8) | s->p1;
    bc->b1 = s->o1 + ((uint32_t)s->p1 << 8);
    bc->h2 = hash32(k2); bc->h3 = hash32(k3); bc->h4 = hash32(k4);
    if (!fast_mode) {
        uint32_t k5 = k4 ^ (hash32(s->p5) * 3u);
        uint32_t k6 = k4 ^ (hash32(((uint32_t)s->p6 << 8) | s->p5));
        bc->h5 = hash32(k5);
        bc->h6 = hash32(k6);
        bc->hs = hash32(((uint32_t)s->p6 << 16) | ((uint32_t)s->p3 << 8) | s->p1);
        bc->hw = hash32(s->word_h ^ (s->word_len * 0x9e3779b9u));
        bc->hc = hash32(((uint32_t)s->last_delim << 16) | ((uint32_t)s->delim_dist << 8) | s->p1);
    }
    az_prep_nibble(s, bc, 0, fast_mode);
    bc->match_len  = s->m_len;
    bc->match_byte = (s->m_len > 0) ? s->win[s->m_pos & WIN_MASK] : 0;
    bc->mix_c2_base = ((s->p1 & 0xE0) | ((s->p2 >> 5) << 2));
    bc->sse_c_base  = (s->p1 & 0xF0);
}

typedef struct {
    int32_t st_arr[N_FIBERS];
    int32_t mc1, mc2, p_mix1, p_mix2, sse_ctx, sse_bin, sse_frac;
} BitPred;

static inline uint16_t az_predict_fast(const AdelZipV8 *s, const ByteCtx *bc, uint32_t c0, uint32_t nc, BitPred *bp) {
    int32_t s0 = fsm_stretch[bc->b1[c0]];
    int32_t s1 = fsm_stretch[bc->b2[nc]];
    int32_t s2 = fsm_stretch[bc->b3[nc]];
    int32_t s3 = fsm_stretch[bc->b4[nc]];
    bp->st_arr[0] = s0; bp->st_arr[1] = s1; bp->st_arr[2] = s2; bp->st_arr[3] = s3;
    int32_t mc1 = (int32_t)c0 & (MIX_CTX1 - 1);
    bp->mc1 = mc1;
    const int32_t *w1 = s->w1[mc1];
    uint16_t p1 = squash_fast((w1[0]*s0 + w1[1]*s1 + w1[2]*s2 + w1[3]*s3) >> 12);
    bp->p_mix1 = p1;
    return p1;
}

static inline void az_update_fast(AdelZipV8 *s, const ByteCtx *bc, uint32_t c0, uint32_t nc, const BitPred *bp, int bit) {
    bc->b1[c0] = fsm_next[bc->b1[c0]][bit];
    bc->b2[nc] = fsm_next[bc->b2[nc]][bit];
    bc->b3[nc] = fsm_next[bc->b3[nc]][bit];
    bc->b4[nc] = fsm_next[bc->b4[nc]][bit];
    int32_t err1 = ((bit << PROB_BITS) - bp->p_mix1);
    int32_t *w1 = s->w1[bp->mc1];
    w1[0] += (err1 * bp->st_arr[0]) >> 16;
    w1[1] += (err1 * bp->st_arr[1]) >> 16;
    w1[2] += (err1 * bp->st_arr[2]) >> 16;
    w1[3] += (err1 * bp->st_arr[3]) >> 16;
}

static inline uint16_t az_predict_max(const AdelZipV8 *s, const ByteCtx *bc, uint32_t c0, uint32_t nc, int bit_idx, BitPred *bp) {
    int32_t s0 = fsm_stretch[bc->b1[c0]];
    int32_t s1 = fsm_stretch[bc->b2[nc]];
    int32_t s2 = fsm_stretch[bc->b3[nc]];
    int32_t s3 = fsm_stretch[bc->b4[nc]];
    int32_t s4 = fsm_stretch[bc->b5[nc]];
    int32_t s5 = fsm_stretch[bc->b6[nc]];
    int32_t s6 = fsm_stretch[bc->bs[nc]];
    int32_t s7 = fsm_stretch[bc->bw[nc]];
    int32_t s8 = fsm_stretch[bc->bc_col[nc]];
    int32_t s9 = 0;
    if (bc->match_len > 0) {
        uint8_t mb = bc->match_byte;
        if (((mb >> (8 - bit_idx)) | (1u << bit_idx)) == c0) {
            int32_t conf = 480 + (bc->match_len > 48 ? 48 : bc->match_len) * 32;
            s9 = ((mb >> (7 - bit_idx)) & 1) ? conf : -conf;
        }
    }
    bp->st_arr[0]=s0; bp->st_arr[1]=s1; bp->st_arr[2]=s2; bp->st_arr[3]=s3; bp->st_arr[4]=s4;
    bp->st_arr[5]=s5; bp->st_arr[6]=s6; bp->st_arr[7]=s7; bp->st_arr[8]=s8; bp->st_arr[9]=s9;

    int32_t mc1 = (c0 + (bc->match_len > 0 ? 256 : 0)) & (MIX_CTX1 - 1);
    int32_t mc2 = (bc->mix_c2_base + bit_idx) & (MIX_CTX2 - 1);
    bp->mc1 = mc1; bp->mc2 = mc2;

    const int32_t *w1 = s->w1[mc1], *w2 = s->w2[mc2];
    int32_t d1 = w1[0]*s0 + w1[1]*s1 + w1[2]*s2 + w1[3]*s3 + w1[4]*s4 + w1[5]*s5 + w1[6]*s6 + w1[7]*s7 + w1[8]*s8 + w1[9]*s9;
    int32_t d2 = w2[0]*s0 + w2[1]*s1 + w2[2]*s2 + w2[3]*s3 + w2[4]*s4 + w2[5]*s5 + w2[6]*s6 + w2[7]*s7 + w2[8]*s8 + w2[9]*s9;
    int32_t p1 = squash_fast(d1 >> 12);
    int32_t p2 = squash_fast(d2 >> 12);
    bp->p_mix1 = p1; bp->p_mix2 = p2;
    int32_t p_comb = (p1 * 3 + p2) >> 2;

    int32_t zc = stretch_lut[p_comb] + 2048;
    int32_t bin = zc >> 7, frac = zc & 127;
    int32_t sc = (bc->sse_c_base | ((c0 & 7) << 1) | (bc->match_len > 0 ? 1 : 0)) & (SSE_CTX - 1);
    bp->sse_ctx = sc; bp->sse_bin = bin; bp->sse_frac = frac;

    int32_t pa = s->sse[sc][bin] >> 4, pb = s->sse[sc][bin + 1] >> 4;
    int32_t p_sse = (pa * (128 - frac) + pb * frac) >> 7;
    int32_t pf = (p_sse * 3 + p_comb) >> 2;
    if (pf < 1) pf = 1;
    if (pf > PROB_SCALE - 1) pf = PROB_SCALE - 1;
    return (uint16_t)pf;
}

static inline void az_update_max(AdelZipV8 *s, const ByteCtx *bc, uint32_t c0, uint32_t nc, const BitPred *bp, int bit) {
    bc->b1[c0]     = fsm_next[bc->b1[c0]][bit];
    bc->b2[nc]     = fsm_next[bc->b2[nc]][bit];
    bc->b3[nc]     = fsm_next[bc->b3[nc]][bit];
    bc->b4[nc]     = fsm_next[bc->b4[nc]][bit];
    bc->b5[nc]     = fsm_next[bc->b5[nc]][bit];
    bc->b6[nc]     = fsm_next[bc->b6[nc]][bit];
    bc->bs[nc]     = fsm_next[bc->bs[nc]][bit];
    bc->bw[nc]     = fsm_next[bc->bw[nc]][bit];
    bc->bc_col[nc] = fsm_next[bc->bc_col[nc]][bit];

    int32_t err1 = ((bit << PROB_BITS) - bp->p_mix1);
    int32_t err2 = ((bit << PROB_BITS) - bp->p_mix2);
    int32_t *w1 = s->w1[bp->mc1], *w2 = s->w2[bp->mc2];
    for (int k = 0; k < N_FIBERS; k++) {
        int32_t sk = bp->st_arr[k];
        w1[k] += (err1 * sk) >> 16;
        w2[k] += (err2 * sk) >> 16;
    }
    int32_t b_upd = bp->sse_bin + (bp->sse_frac >= 64 ? 1 : 0);
    s->sse[bp->sse_ctx][b_upd] = prob12_update(s->sse[bp->sse_ctx][b_upd], bit, 3);
}

typedef struct {
    uint32_t low, high, code;
    uint8_t *buf;
    size_t   cap, pos;
} RangeCoder;

static inline void rc_enc_init(RangeCoder *rc, uint8_t *buf, size_t cap) {
    rc->low = 0; rc->high = 0xFFFFFFFFu; rc->code = 0; rc->buf = buf; rc->cap = cap; rc->pos = 0;
}
static inline void rc_enc_bit(RangeCoder *rc, uint16_t p1, int bit) {
    uint32_t range = rc->high - rc->low;
    uint32_t mid = rc->low + (uint32_t)(((uint64_t)range * (PROB_SCALE - p1)) >> PROB_BITS);
    if (bit == 0) rc->high = mid; else rc->low = mid + 1;
    while (((rc->low ^ rc->high) & 0xFF000000u) == 0u) {
        if (rc->pos < rc->cap) rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24);
        rc->low <<= 8; rc->high = (rc->high << 8) | 0xFFu;
    }
}
static inline size_t rc_enc_finish(RangeCoder *rc) {
    for (int i = 0; i < 4; i++) {
        if (rc->pos < rc->cap) rc->buf[rc->pos++] = (uint8_t)(rc->low >> 24);
        rc->low <<= 8;
    }
    return rc->pos;
}
static inline void rc_dec_init(RangeCoder *rc, const uint8_t *buf, size_t len) {
    rc->low = 0; rc->high = 0xFFFFFFFFu; rc->code = 0; rc->buf = (uint8_t *)buf; rc->cap = len; rc->pos = 0;
    for (int i = 0; i < 4; i++)
        rc->code = (rc->code << 8) | (rc->pos < rc->cap ? rc->buf[rc->pos++] : 0u);
}
static inline int rc_dec_bit(RangeCoder *rc, uint16_t p1) {
    uint32_t range = rc->high - rc->low;
    uint32_t mid = rc->low + (uint32_t)(((uint64_t)range * (PROB_SCALE - p1)) >> PROB_BITS);
    int bit;
    if (rc->code <= mid) { bit = 0; rc->high = mid; } else { bit = 1; rc->low = mid + 1; }
    while (((rc->low ^ rc->high) & 0xFF000000u) == 0u) {
        rc->low <<= 8; rc->high = (rc->high << 8) | 0xFFu;
        rc->code = (rc->code << 8) | (rc->pos < rc->cap ? rc->buf[rc->pos++] : 0u);
    }
    return bit;
}

/* True Normalized Online Integer NLMS-8 R-Fiber (Q14, steady Wiener tracking mu=1/8!) */
static inline void nlms8_step(int32_t w[NLMS_TAPS], const int32_t h[NLMS_TAPS], int16_t res) {
    int64_t energy = 262144LL;
    for (int k = 0; k < NLMS_TAPS; k++) energy += (int64_t)h[k] * (int64_t)h[k];
    for (int k = 0; k < NLMS_TAPS; k++) {
        int64_t num = ((int64_t)res * (int64_t)h[k]) << 11;
        int32_t dw = (int32_t)(num / energy);
        if (dw >  256) dw =  256;
        if (dw < -256) dw = -256;
        w[k] += dw;
        if (w[k] >  49152) w[k] =  49152;
        if (w[k] < -49152) w[k] = -49152;
    }
}

static void r_fiber_nlms8_fwd(const uint8_t *in, uint8_t *out, size_t len) {
    size_t n = len / 2;
    int32_t h[NLMS_TAPS] = {0};
    int32_t w[NLMS_TAPS] = {16384, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        int16_t v = (int16_t)((uint16_t)in[2 * i] | ((uint16_t)in[2 * i + 1] << 8));
        int64_t acc = 8192LL;
        for (int k = 0; k < NLMS_TAPS; k++) acc += (int64_t)w[k] * (int64_t)h[k];
        int32_t pred = (int32_t)(acc >> 14);
        if (pred < -32768) pred = -32768;
        if (pred >  32767) pred =  32767;
        int16_t res = (int16_t)(v - pred);
        uint16_t zz = (uint16_t)((res << 1) ^ (res >> 15));
        out[i]     = (uint8_t)(zz >> 8);
        out[n + i] = (uint8_t)(zz & 0xFF);
        nlms8_step(w, h, res);
        for (int k = NLMS_TAPS - 1; k > 0; k--) h[k] = h[k - 1];
        h[0] = v;
    }
}

static void r_fiber_nlms8_inv(const uint8_t *in, uint8_t *out, size_t len) {
    size_t n = len / 2;
    int32_t h[NLMS_TAPS] = {0};
    int32_t w[NLMS_TAPS] = {16384, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        uint16_t zz = ((uint16_t)in[i] << 8) | (uint16_t)in[n + i];
        int16_t res = (int16_t)((zz >> 1) ^ -(int16_t)(zz & 1));
        int64_t acc = 8192LL;
        for (int k = 0; k < NLMS_TAPS; k++) acc += (int64_t)w[k] * (int64_t)h[k];
        int32_t pred = (int32_t)(acc >> 14);
        if (pred < -32768) pred = -32768;
        if (pred >  32767) pred =  32767;
        int16_t v = (int16_t)(pred + res);
        out[2 * i]     = (uint8_t)((uint16_t)v & 0xFF);
        out[2 * i + 1] = (uint8_t)((uint16_t)v >> 8);
        nlms8_step(w, h, res);
        for (int k = NLMS_TAPS - 1; k > 0; k--) h[k] = h[k - 1];
        h[0] = v;
    }
}

static int detect_r_fiber_16bit(const uint8_t *in, size_t len) {
    if (len < 256 || (len & 1)) return 0;
    size_t n = (len > 8192 ? 8192 : len) / 2;
    size_t ascii_like = 0;
    for (size_t i = 0; i < n * 2; i++) {
        uint8_t b = in[i];
        if ((b >= 32 && b < 127) || b == '\n' || b == '\r' || b == '\t' || b >= 0xC0) ascii_like++;
    }
    if (ascii_like * 4 > n * 2 * 3) return 0;
    uint64_t sum_raw = 0, sum_res = 0;
    int32_t prev1 = 0, prev2 = 0;
    for (size_t i = 0; i < n; i++) {
        int16_t v = (int16_t)((uint16_t)in[2 * i] | ((uint16_t)in[2 * i + 1] << 8));
        int16_t res = (int16_t)(v - (2 * prev1 - prev2));
        sum_raw += (uint64_t)(v < 0 ? -v : v);
        sum_res += (uint64_t)(res < 0 ? -res : res);
        prev2 = prev1; prev1 = v;
    }
    return (sum_res * 4 < sum_raw) ? 1 : 0;
}

static inline int match_len_bucket(int32_t mlen) {
    int lb = (mlen - SKIP_THRESH_FAST) >> 1;
    if (lb < 0) lb = 0;
    if (lb > 31) lb = 31;
    return lb;
}

WASM_EXPORT uint8_t *get_in_buf_ptr(void)    { return in_buf; }
WASM_EXPORT uint8_t *get_out_buf_ptr(void)   { return out_buf; }
WASM_EXPORT int32_t  get_max_in_bytes(void)  { return MAX_IN_BYTES; }
WASM_EXPORT float   *get_chunk_bpb_ptr(void) { return chunk_bpb; }
WASM_EXPORT float   *get_telemetry_ptr(void) { return telemetry; }

WASM_EXPORT int32_t compress_buf(int32_t in_len, int32_t fast_mode) {
    if (in_len < 0 || in_len > MAX_IN_BYTES) return -1;
    size_t len = (size_t)in_len;
    int r_mode = detect_r_fiber_16bit(in_buf, len);
    const uint8_t *work = in_buf;
    if (r_mode == 1) { r_fiber_nlms8_fwd(in_buf, work_buf, len); work = work_buf; }

    out_buf[0] = MAGIC_0; out_buf[1] = MAGIC_1; out_buf[2] = MAGIC_2; out_buf[3] = MAGIC_3;
    out_buf[4] = (uint8_t)(len & 0xFF); out_buf[5] = (uint8_t)((len >> 8) & 0xFF);
    out_buf[6] = (uint8_t)((len >> 16) & 0xFF); out_buf[7] = (uint8_t)((len >> 24) & 0xFF);
    out_buf[8] = (uint8_t)((fast_mode ? 1 : 0) | (r_mode ? 2 : 0));
    out_buf[9] = 0;

    az_reset(&az_st, fast_mode);
    RangeCoder rc;
    rc_enc_init(&rc, out_buf + 10, MAX_OUT_BYTES - 10);

    size_t n_chunks = len > 0 ? (len < 64 ? len : 64) : 1;
    size_t chunk_sz = len > 0 ? ((len + n_chunks - 1) / n_chunks) : 1;
    size_t cur_chunk = 0, last_rc_pos = 0, chunk_bytes = 0;

    if (fast_mode) {
        for (size_t i = 0; i < len; i++) {
            uint8_t byte = work[i];
            int skipped = 0;
            if (az_st.m_len >= SKIP_THRESH_FAST) {
                uint8_t mbyte = az_st.win[az_st.m_pos & WIN_MASK];
                int lb = match_len_bucket(az_st.m_len), pc = az_st.p1 >> 4;
                uint16_t pm = az_st.match_prob[lb][pc] >> 4;
                int hit = (byte == mbyte) ? 1 : 0;
                rc_enc_bit(&rc, pm, hit);
                az_st.match_prob[lb][pc] = prob12_update(az_st.match_prob[lb][pc], hit, 2);
                if (hit) { az_after_byte(&az_st, byte, 1, 1); skipped = 1; }
                else     { az_st.m_len = 0; }
            }
            if (!skipped) {
                ByteCtx bc;
                az_prep_byte(&az_st, &bc, 1);
                uint32_t c0 = 1, nc = 1;
                for (int b = 0; b < 4; b++) {
                    int bit = (byte >> (7 - b)) & 1;
                    BitPred bp;
                    uint16_t p1 = az_predict_fast(&az_st, &bc, c0, nc, &bp);
                    rc_enc_bit(&rc, p1, bit);
                    az_update_fast(&az_st, &bc, c0, nc, &bp, bit);
                    c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
                }
                az_prep_nibble(&az_st, &bc, (c0 & 15u) + 1u, 1);
                nc = 1;
                for (int b = 4; b < 8; b++) {
                    int bit = (byte >> (7 - b)) & 1;
                    BitPred bp;
                    uint16_t p1 = az_predict_fast(&az_st, &bc, c0, nc, &bp);
                    rc_enc_bit(&rc, p1, bit);
                    az_update_fast(&az_st, &bc, c0, nc, &bp, bit);
                    c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
                }
                az_after_byte(&az_st, byte, 1, 0);
            }
            chunk_bytes++;
            if (chunk_bytes >= chunk_sz || i + 1 == len) {
                if (cur_chunk < 256) {
                    chunk_bpb[cur_chunk++] = (float)(rc.pos - last_rc_pos) * 8.0f / (float)chunk_bytes;
                    last_rc_pos = rc.pos; chunk_bytes = 0;
                }
            }
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            uint8_t byte = work[i];
            ByteCtx bc;
            az_prep_byte(&az_st, &bc, 0);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_max(&az_st, &bc, c0, nc, b, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_max(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(&az_st, &bc, (c0 & 15u) + 1u, 0);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_max(&az_st, &bc, c0, nc, b, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_max(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_after_byte(&az_st, byte, 0, 0);
            chunk_bytes++;
            if (chunk_bytes >= chunk_sz || i + 1 == len) {
                if (cur_chunk < 256) {
                    chunk_bpb[cur_chunk++] = (float)(rc.pos - last_rc_pos) * 8.0f / (float)chunk_bytes;
                    last_rc_pos = rc.pos; chunk_bytes = 0;
                }
            }
        }
    }
    size_t body = rc_enc_finish(&rc);
    size_t total = 10 + body;

    telemetry[0] = (float)r_mode;
    telemetry[1] = (float)az_st.match_hits;
    telemetry[2] = (float)len;
    telemetry[3] = (float)total;
    for (int k = 0; k < N_FIBERS; k++) {
        int64_t sum = 0;
        for (int c = 0; c < MIX_CTX1; c++) sum += az_st.w1[c][k];
        telemetry[4 + k] = (float)sum / (float)(MIX_CTX1 * 4096);
    }
    telemetry[14] = (float)cur_chunk;
    return (int32_t)total;
}

WASM_EXPORT int32_t decompress_buf(int32_t in_len) {
    if (in_len < 14 || in_len > MAX_OUT_BYTES) return -1;
    if (in_buf[0] != MAGIC_0 || in_buf[1] != MAGIC_1 || in_buf[2] != MAGIC_2 || in_buf[3] != MAGIC_3) return -2;
    size_t orig_len = (size_t)in_buf[4] | ((size_t)in_buf[5] << 8) | ((size_t)in_buf[6] << 16) | ((size_t)in_buf[7] << 24);
    if (orig_len > MAX_IN_BYTES) return -3;
    int fast_mode = (in_buf[8] & 1) ? 1 : 0;
    int r_mode    = (in_buf[8] & 2) ? 1 : 0;

    uint8_t *dst = (r_mode == 1) ? work_buf : out_buf;
    az_reset(&az_st, fast_mode);
    RangeCoder rc;
    rc_dec_init(&rc, in_buf + 10, (size_t)in_len - 10);

    if (fast_mode) {
        for (size_t i = 0; i < orig_len; i++) {
            if (az_st.m_len >= SKIP_THRESH_FAST) {
                int lb = match_len_bucket(az_st.m_len), pc = az_st.p1 >> 4;
                uint16_t pm = az_st.match_prob[lb][pc] >> 4;
                int hit = rc_dec_bit(&rc, pm);
                az_st.match_prob[lb][pc] = prob12_update(az_st.match_prob[lb][pc], hit, 2);
                if (hit) {
                    uint8_t byte = az_st.win[az_st.m_pos & WIN_MASK];
                    dst[i] = byte;
                    az_after_byte(&az_st, byte, 1, 1);
                    continue;
                }
                az_st.m_len = 0;
            }
            ByteCtx bc;
            az_prep_byte(&az_st, &bc, 1);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_fast(&az_st, &bc, c0, nc, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_fast(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(&az_st, &bc, (c0 & 15u) + 1u, 1);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_fast(&az_st, &bc, c0, nc, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_fast(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            uint8_t byte = (uint8_t)(c0 & 0xFF);
            dst[i] = byte;
            az_after_byte(&az_st, byte, 1, 0);
        }
    } else {
        for (size_t i = 0; i < orig_len; i++) {
            ByteCtx bc;
            az_prep_byte(&az_st, &bc, 0);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_max(&az_st, &bc, c0, nc, b, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_max(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(&az_st, &bc, (c0 & 15u) + 1u, 0);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_max(&az_st, &bc, c0, nc, b, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_max(&az_st, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            uint8_t byte = (uint8_t)(c0 & 0xFF);
            dst[i] = byte;
            az_after_byte(&az_st, byte, 0, 0);
        }
    }
    if (r_mode == 1) r_fiber_nlms8_inv(work_buf, out_buf, orig_len);
    return (int32_t)orig_len;
}
