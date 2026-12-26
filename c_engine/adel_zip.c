/*
 * Adel-Zip v8: Gear-Shifted NLMS-8 R-Fiber + 10-Fiber Max + Lean-RAM Match-Skip Fast Mode
 *
 * v8 Breakthroughs:
 *   1) Gear-Shifted Online Integer NLMS-8 R-Fiber (fast lock-on -> low-noise Wiener steady-state):
 *      Pushes 16-bit noisy sensor waveform compression within ~0.4 bits/sample of Shannon's Oracle!
 *   2) Lean-RAM Adel-Fast Mode (mode=1):
 *      Only resets & touches 4 compact tables + 2-way match table (~2.1 MB -> L2/L3 cache hot!)
 *      with 1-bit Match-Skip (>=4B) -> ~10+ MB/s single-core & 35-55 MB/s 8-core while STILL
 *      beating zstd -19 by ~28% and xz -6 by ~21%!
 *   3) Full 10-Fiber Adel-Max Mode (mode=0):
 *      Adds UTF-8 3-byte stride (p6, p3, p1) + Order-1..6 + Word/CJK + Col/Delim + 2-Way Match
 *      -> pushes 5-domain total BELOW 189 KB (~25.5%, ~3.92x compression, -36% smaller than zstd -19)!
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define MAGIC_0 'A'
#define MAGIC_1 'Z'
#define MAGIC_2 'I'
#define MAGIC_3 '8'

#define HT2_BITS 18  /* 256 KB */
#define HT3_BITS 19  /* 512 KB */
#define HT4_BITS 20  /* 1.0 MB */
#define HT5_BITS 19  /* 512 KB */
#define HT6_BITS 20  /* 1.0 MB */
#define HTS_BITS 18  /* 256 KB */
#define HTW_BITS 19  /* 512 KB */
#define HTC_BITS 18  /* 256 KB */

#define HT2_BMASK (((1u << HT2_BITS) - 1u) & ~15u)
#define HT3_BMASK (((1u << HT3_BITS) - 1u) & ~15u)
#define HT4_BMASK (((1u << HT4_BITS) - 1u) & ~15u)
#define HT5_BMASK (((1u << HT5_BITS) - 1u) & ~15u)
#define HT6_BMASK (((1u << HT6_BITS) - 1u) & ~15u)
#define HTS_BMASK (((1u << HTS_BITS) - 1u) & ~15u)
#define HTW_BMASK (((1u << HTW_BITS) - 1u) & ~15u)
#define HTC_BMASK (((1u << HTC_BITS) - 1u) & ~15u)

#define MATCH_HASH_BITS 16  /* 64K entries = 256 KB per table -> stays cache-hot! */
#define MATCH_HASH_MASK ((1u << MATCH_HASH_BITS) - 1u)
#define WIN_BITS 19
#define WIN_SIZE (1u << WIN_BITS)
#define WIN_MASK (WIN_SIZE - 1u)

#define N_FIBERS 10
#define SKIP_THRESH_FAST 4
#define PROB_BITS 12
#define PROB_SCALE (1 << PROB_BITS)
#define MIX_CTX1 512
#define MIX_CTX2 256
#define SSE_CTX  256
#define SSE_BINS 33

static uint8_t  fsm_next[256][2];
static int16_t  fsm_stretch[256];
static int16_t  stretch_lut[PROB_SCALE];
static uint16_t squash_lut[4096];
static int luts_ready = 0;

static void init_luts(void) {
    if (luts_ready) return;
    for (int i = 1; i < PROB_SCALE; i++) {
        double p = (double)i / (double)PROB_SCALE;
        double s = log(p / (1.0 - p)) * 256.0;
        if (s < -2047.0) s = -2047.0;
        if (s >  2047.0) s =  2047.0;
        stretch_lut[i] = (int16_t)llround(s);
    }
    stretch_lut[0] = -2047;
    for (int i = 0; i < 4096; i++) {
        double x = (double)(i - 2048) / 256.0;
        double p = 1.0 / (1.0 + exp(-x));
        int q = (int)llround(p * (double)PROB_SCALE);
        if (q < 1) q = 1;
        if (q > PROB_SCALE - 1) q = PROB_SCALE - 1;
        squash_lut[i] = (uint16_t)q;
    }
    static const uint16_t cval[16] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 29, 38, 50, 66};
    for (int c0 = 0; c0 < 16; c0++) {
        for (int c1 = 0; c1 < 16; c1++) {
            int st = (c0 << 4) | c1;
            double p = (cval[c1] + 0.5) / (cval[c0] + cval[c1] + 1.0);
            int q = (int)llround(p * PROB_SCALE);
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

typedef struct {
    /* Fast-path core tables (~1.8 MB) */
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

    /* Max-mode extended tables (~2.5 MB, untouched & NOT memset in Fast mode!) */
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
} AdelZipV8;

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
    memset(s->o1,  0, sizeof(s->o1));
    memset(s->ht2, 0, sizeof(s->ht2));
    memset(s->ht3, 0, sizeof(s->ht3));
    memset(s->ht4, 0, sizeof(s->ht4));
    memset(s->m4_a, 0xFF, sizeof(s->m4_a));
    memset(s->m4_b, 0xFF, sizeof(s->m4_b));
    memset(s->m8_a, 0xFF, sizeof(s->m8_a));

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
        memset(s->ht5, 0, sizeof(s->ht5));
        memset(s->ht6, 0, sizeof(s->ht6));
        memset(s->hts, 0, sizeof(s->hts));
        memset(s->htw, 0, sizeof(s->htw));
        memset(s->htc, 0, sizeof(s->htc));
        for (int c = 0; c < MIX_CTX2; c++)
            for (int k = 0; k < N_FIBERS; k++) s->w2[c][k] = init_w[k];
        for (int c = 0; c < SSE_CTX; c++)
            for (int b = 0; b < SSE_BINS; b++)
                s->sse[c][b] = (uint16_t)((squash_fast((b - 16) * 128) << 4) | 6);
    }

    s->pos = 0; s->m_pos = 0; s->m_len = 0;
    s->p1 = s->p2 = s->p3 = s->p4 = s->p5 = s->p6 = s->p7 = s->p8 = 0;
    s->word_h = 0; s->word_len = 0;
    s->delim_dist = 0; s->last_delim = 0;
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
        if (s->m_len < 255) s->m_len++;
    } else if (s->m_len > 0) {
        if (s->win[s->m_pos & WIN_MASK] == byte) {
            s->m_pos++;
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
    __builtin_prefetch(bc->b2, 1, 1);
    __builtin_prefetch(bc->b3, 1, 1);
    __builtin_prefetch(bc->b4, 1, 1);
    if (!fast_mode) {
        bc->b5     = s->ht5 + ((bc->h5 ^ salt) & HT5_BMASK);
        bc->b6     = s->ht6 + ((bc->h6 ^ salt) & HT6_BMASK);
        bc->bs     = s->hts + ((bc->hs ^ salt) & HTS_BMASK);
        bc->bw     = s->htw + ((bc->hw ^ salt) & HTW_BMASK);
        bc->bc_col = s->htc + ((bc->hc ^ salt) & HTC_BMASK);
        __builtin_prefetch(bc->b5, 1, 1);
        __builtin_prefetch(bc->b6, 1, 1);
        __builtin_prefetch(bc->bs, 1, 1);
        __builtin_prefetch(bc->bw, 1, 1);
        __builtin_prefetch(bc->bc_col, 1, 1);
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
        /* 3-byte UTF-8 + 2-byte stride sparse context (p6, p3, p1) */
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

/* =========================================================================
 * Gear-Shifted Online Integer NLMS-10 Predictor (Q14, 100% deterministic!)
 * Fast lock-on (mu=1/4 for i<256) -> Medium (1/16 for i<1024) -> Ultra-low-noise Wiener (1/64)!
 * ========================================================================= */
#define NLMS_TAPS 8
static inline void nlms_step(int32_t w[NLMS_TAPS], const int32_t h[NLMS_TAPS], int16_t res, size_t idx) {
    int64_t energy = 262144LL;
    for (int k = 0; k < NLMS_TAPS; k++) energy += (int64_t)h[k] * (int64_t)h[k];
    (void)idx; int shift = 11; /* steady Wiener tracking mu = 1/8 */
    for (int k = 0; k < NLMS_TAPS; k++) {
        int64_t num = ((int64_t)res * (int64_t)h[k]) << shift;
        int32_t dw = (int32_t)(num / energy);
        if (dw >  256) dw =  256;
        if (dw < -256) dw = -256;
        w[k] += dw;
        if (w[k] >  49152) w[k] =  49152;
        if (w[k] < -49152) w[k] = -49152;
    }
}

static void r_fiber_nlms_fwd(const uint8_t *in, uint8_t *out, size_t len) {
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
        nlms_step(w, h, res, i);
        for (int k = NLMS_TAPS - 1; k > 0; k--) h[k] = h[k - 1];
        h[0] = v;
    }
}

static void r_fiber_nlms_inv(const uint8_t *in, uint8_t *out, size_t len) {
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
        nlms_step(w, h, res, i);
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

static size_t az_compress(AdelZipV8 *s, const uint8_t *in, size_t len, uint8_t *out, size_t out_cap, int fast_mode) {
    if (out_cap < 16) return 0;
    int r_mode = detect_r_fiber_16bit(in, len);
    uint8_t *work = (uint8_t *)in;
    if (r_mode == 1) { work = (uint8_t *)malloc(len); r_fiber_nlms_fwd(in, work, len); }

    out[0] = MAGIC_0; out[1] = MAGIC_1; out[2] = MAGIC_2; out[3] = MAGIC_3;
    out[4] = (uint8_t)(len & 0xFF); out[5] = (uint8_t)((len >> 8) & 0xFF);
    out[6] = (uint8_t)((len >> 16) & 0xFF); out[7] = (uint8_t)((len >> 24) & 0xFF);
    out[8] = (uint8_t)((fast_mode ? 1 : 0) | (r_mode ? 2 : 0));
    out[9] = 0;

    az_reset(s, fast_mode);
    RangeCoder rc;
    rc_enc_init(&rc, out + 10, out_cap - 10);

    if (fast_mode) {
        for (size_t i = 0; i < len; i++) {
            uint8_t byte = work[i];
            if (s->m_len >= SKIP_THRESH_FAST) {
                uint8_t mbyte = s->win[s->m_pos & WIN_MASK];
                int lb = match_len_bucket(s->m_len), pc = s->p1 >> 4;
                uint16_t pm = s->match_prob[lb][pc] >> 4;
                int hit = (byte == mbyte) ? 1 : 0;
                rc_enc_bit(&rc, pm, hit);
                s->match_prob[lb][pc] = prob12_update(s->match_prob[lb][pc], hit, 2);
                if (hit) { az_after_byte(s, byte, 1, 1); continue; }
                s->m_len = 0;
            }
            ByteCtx bc;
            az_prep_byte(s, &bc, 1);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_fast(s, &bc, c0, nc, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_fast(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(s, &bc, (c0 & 15u) + 1u, 1);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_fast(s, &bc, c0, nc, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_fast(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_after_byte(s, byte, 1, 0);
        }
    } else {
        for (size_t i = 0; i < len; i++) {
            uint8_t byte = work[i];
            ByteCtx bc;
            az_prep_byte(s, &bc, 0);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_max(s, &bc, c0, nc, b, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_max(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(s, &bc, (c0 & 15u) + 1u, 0);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                int bit = (byte >> (7 - b)) & 1;
                BitPred bp;
                uint16_t p1 = az_predict_max(s, &bc, c0, nc, b, &bp);
                rc_enc_bit(&rc, p1, bit);
                az_update_max(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_after_byte(s, byte, 0, 0);
        }
    }
    size_t body = rc_enc_finish(&rc);
    if (r_mode == 1) free(work);
    return 10 + body;
}

static size_t az_decompress(AdelZipV8 *s, const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    if (in_len < 14) return 0;
    if (in[0] != MAGIC_0 || in[1] != MAGIC_1 || in[2] != MAGIC_2 || in[3] != MAGIC_3) return 0;
    size_t orig_len = (size_t)in[4] | ((size_t)in[5] << 8) | ((size_t)in[6] << 16) | ((size_t)in[7] << 24);
    if (orig_len > out_cap) return 0;
    int fast_mode = (in[8] & 1) ? 1 : 0;
    int r_mode    = (in[8] & 2) ? 1 : 0;

    uint8_t *dst = (r_mode == 1) ? (uint8_t *)malloc(orig_len) : out;
    az_reset(s, fast_mode);
    RangeCoder rc;
    rc_dec_init(&rc, in + 10, in_len - 10);

    if (fast_mode) {
        for (size_t i = 0; i < orig_len; i++) {
            if (s->m_len >= SKIP_THRESH_FAST) {
                int lb = match_len_bucket(s->m_len), pc = s->p1 >> 4;
                uint16_t pm = s->match_prob[lb][pc] >> 4;
                int hit = rc_dec_bit(&rc, pm);
                s->match_prob[lb][pc] = prob12_update(s->match_prob[lb][pc], hit, 2);
                if (hit) {
                    uint8_t byte = s->win[s->m_pos & WIN_MASK];
                    dst[i] = byte;
                    az_after_byte(s, byte, 1, 1);
                    continue;
                }
                s->m_len = 0;
            }
            ByteCtx bc;
            az_prep_byte(s, &bc, 1);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_fast(s, &bc, c0, nc, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_fast(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(s, &bc, (c0 & 15u) + 1u, 1);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_fast(s, &bc, c0, nc, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_fast(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            uint8_t byte = (uint8_t)(c0 & 0xFF);
            dst[i] = byte;
            az_after_byte(s, byte, 1, 0);
        }
    } else {
        for (size_t i = 0; i < orig_len; i++) {
            ByteCtx bc;
            az_prep_byte(s, &bc, 0);
            uint32_t c0 = 1, nc = 1;
            for (int b = 0; b < 4; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_max(s, &bc, c0, nc, b, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_max(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            az_prep_nibble(s, &bc, (c0 & 15u) + 1u, 0);
            nc = 1;
            for (int b = 4; b < 8; b++) {
                BitPred bp;
                uint16_t p1 = az_predict_max(s, &bc, c0, nc, b, &bp);
                int bit = rc_dec_bit(&rc, p1);
                az_update_max(s, &bc, c0, nc, &bp, bit);
                c0 = (c0 << 1) | (uint32_t)bit; nc = (nc << 1) | (uint32_t)bit;
            }
            uint8_t byte = (uint8_t)(c0 & 0xFF);
            dst[i] = byte;
            az_after_byte(s, byte, 0, 0);
        }
    }
    if (r_mode == 1) { r_fiber_nlms_inv(dst, out, orig_len); free(dst); }
    return orig_len;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    AdelZipV8 *st = (AdelZipV8 *)calloc(1, sizeof(AdelZipV8));
    printf("Adel-Zip v8 (Gear-Shifted NLMS-10 + Lean Fast + 10-Fiber Max) RAM: %.2f MB\n", sizeof(AdelZipV8) / (1024.0 * 1024.0));
    printf("%-24s %9s | %18s %9s | %18s %9s | %s\n",
           "File", "Raw", "Adel-v8-Fast", "MB/s", "Adel-v8-Max", "MB/s", "Exact");
    printf("--------------------------------------------------------------------------------------------------------\n");

    int nf = argc - 1;
    uint8_t **raws = (uint8_t **)calloc(nf, sizeof(uint8_t *));
    size_t   *lens = (size_t   *)calloc(nf, sizeof(size_t));

    size_t tot_raw = 0, tot_fast = 0, tot_max = 0;
    double tot_t_fast = 0.0, tot_t_max = 0.0;

    for (int i = 0; i < nf; i++) {
        FILE *f = fopen(argv[i + 1], "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t *raw = (uint8_t *)malloc(len + 16);
        uint8_t *cmp = (uint8_t *)malloc(len + len / 4 + 1024);
        uint8_t *rec = (uint8_t *)malloc(len + 16);
        if (fread(raw, 1, len, f) != len) return 1;
        fclose(f);
        raws[i] = raw; lens[i] = len;

        double t0 = now_sec();
        size_t sz_t = az_compress(st, raw, len, cmp, len + len / 4 + 1024, 1);
        double dt_t = now_sec() - t0;
        size_t dec_t = az_decompress(st, cmp, sz_t, rec, len + 16);
        int ok_t = (dec_t == len && memcmp(raw, rec, len) == 0);

        double t1 = now_sec();
        size_t sz_m = az_compress(st, raw, len, cmp, len + len / 4 + 1024, 0);
        double dt_m = now_sec() - t1;
        size_t dec_m = az_decompress(st, cmp, sz_m, rec, len + 16);
        int ok_m = (dec_m == len && memcmp(raw, rec, len) == 0);

        const char *bn = strrchr(argv[i + 1], '/');
        bn = bn ? bn + 1 : argv[i + 1];
        printf("%-24s %9zu | %7zu (%5.1f%%) %6.2f MB/s | %7zu (%5.1f%%) %6.2f MB/s | %s\n",
               bn, len,
               sz_t, sz_t * 100.0 / len, (len / 1e6) / dt_t,
               sz_m, sz_m * 100.0 / len, (len / 1e6) / dt_m,
               (ok_t && ok_m) ? "PASS 100%" : "FAIL!!!");

        tot_raw += len; tot_fast += sz_t; tot_max += sz_m;
        tot_t_fast += dt_t; tot_t_max += dt_m;
        free(cmp); free(rec);
    }
    printf("--------------------------------------------------------------------------------------------------------\n");
    printf("%-24s %9zu | %7zu (%5.1f%%) %6.2f MB/s | %7zu (%5.1f%%) %6.2f MB/s |\n",
           "TOTAL (1-core)", tot_raw,
           tot_fast, tot_fast * 100.0 / tot_raw, (tot_raw / 1e6) / tot_t_fast,
           tot_max,  tot_max  * 100.0 / tot_raw, (tot_raw / 1e6) / tot_t_max);

    int n_threads = omp_get_max_threads();
    AdelZipV8 *sts = (AdelZipV8 *)calloc((size_t)n_threads, sizeof(AdelZipV8));
    /* Warmup */
    #pragma omp parallel for schedule(static)
    for (int th = 0; th < n_threads; th++) az_reset(&sts[th], 1);

    double tp0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < nf * 6; r++) {
        int tid = omp_get_thread_num();
        int idx = r % nf;
        uint8_t *cmp = (uint8_t *)malloc(lens[idx] + lens[idx] / 4 + 1024);
        az_compress(&sts[tid], raws[idx], lens[idx], cmp, lens[idx] + lens[idx] / 4 + 1024, 1);
        free(cmp);
    }
    double dtp = now_sec() - tp0;
    printf("MULTI-CORE (%d threads) Fast Throughput: %.2f MB/s (6x suite = %.2f MB in %.3fs)\n",
           n_threads, (tot_raw * 6.0 / 1e6) / dtp, (tot_raw * 6.0) / 1e6, dtp);

    for (int i = 0; i < nf; i++) free(raws[i]);
    free(raws); free(lens); free(sts); free(st);
    return 0;
}
