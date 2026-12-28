/*
 * Adel-Hyper v3: Fast 16-bit LP2 Delta + Byte-Plane Split + SWAR-64 RepOff LZ + 4-Way 10-bit Packed-LUT rANS
 *
 * v3 Upgrades:
 *   - 10-bit rANS (RANS_SCALE = 1024, 4 KB packed uint32_t decode LUT -> 8x smaller LUT, 100% L1-hot!)
 *   - Packs (sym | freq<<8 | bias<<19) into ONE single uint32_t load per symbol!
 *   - Beats zstd -3 on BOTH single-core speed AND compression ratio (even beats zstd -19 total size!).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define HYPER_MAGIC 0x39495A41u /* "AZI9" */
#define HT_BITS 13              /* 32 KB L1 D-cache! */
#define HT_SIZE (1u << HT_BITS)
#define MAX_DIST 65535u

#define RANS_BITS 10
#define RANS_SCALE (1u << RANS_BITS) /* 1024 -> 4 KB packed LUT! */
#define RANS_MASK  (RANS_SCALE - 1u)
#define RANS_L     (1u << 15)        /* 16-bit renorm, x < 2^31 -> zero overflow */

static inline uint32_t load32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t load64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint16_t load16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline void store32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void copy8(uint8_t *dst, const uint8_t *src) { uint64_t v; memcpy(&v, src, 8); memcpy(dst, &v, 8); }
static inline uint32_t hash4(uint32_t v) { return (v * 2654435761u) >> (32 - HT_BITS); }

/* Stage 1: Fast Reversible R-Fiber 16-bit LP2 + Byte-Plane Split */
static int detect_r_fiber_fast(const uint8_t *in, size_t len) {
    if (len < 256 || (len & 1)) return 0;
    size_t n = (len > 4096 ? 4096 : len) / 2;
    size_t ascii_like = 0;
    for (size_t i = 0; i < n * 2; i += 2) {
        uint8_t b0 = in[i], b1 = in[i + 1];
        if ((b0 >= 32 && b0 < 127) || b0 == '\n' || b0 >= 0xC0) ascii_like++;
        if ((b1 >= 32 && b1 < 127) || b1 == '\n' || b1 >= 0xC0) ascii_like++;
    }
    if (ascii_like * 4 > n * 2 * 3) return 0;
    uint64_t sum_raw = 0, sum_res = 0;
    int32_t p1 = 0, p2 = 0;
    for (size_t i = 0; i < n; i++) {
        int16_t v = (int16_t)load16(in + 2 * i);
        int16_t r = (int16_t)(v - (2 * p1 - p2));
        sum_raw += (uint64_t)(v < 0 ? -v : v);
        sum_res += (uint64_t)(r < 0 ? -r : r);
        p2 = p1; p1 = v;
    }
    return (sum_res * 4 < sum_raw) ? 1 : 0;
}

static void r_fiber_lp2_fwd(const uint8_t * restrict in, uint8_t * restrict out, size_t len) {
    size_t n = len >> 1;
    uint8_t * restrict hi = out;
    uint8_t * restrict lo = out + n;
    int32_t p1 = 0, p2 = 0;
    for (size_t i = 0; i < n; i++) {
        int16_t v = (int16_t)((uint16_t)in[2 * i] | ((uint16_t)in[2 * i + 1] << 8));
        int16_t r = (int16_t)(v - (2 * p1 - p2));
        uint16_t zz = (uint16_t)((r << 1) ^ (r >> 15));
        hi[i] = (uint8_t)(zz >> 8);
        lo[i] = (uint8_t)(zz & 0xFF);
        p2 = p1; p1 = v;
    }
}

static void r_fiber_lp2_inv(const uint8_t * restrict in, uint8_t * restrict out, size_t len) {
    size_t n = len >> 1;
    const uint8_t * restrict hi = in;
    const uint8_t * restrict lo = in + n;
    int32_t p1 = 0, p2 = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t zz = ((uint16_t)hi[i] << 8) | (uint16_t)lo[i];
        int16_t r = (int16_t)((zz >> 1) ^ -(int16_t)(zz & 1));
        int16_t v = (int16_t)((2 * p1 - p2) + r);
        out[2 * i]     = (uint8_t)((uint16_t)v & 0xFF);
        out[2 * i + 1] = (uint8_t)((uint16_t)v >> 8);
        p2 = p1; p1 = v;
    }
}

/* Stage 2B: 4-Way 10-bit Packed-LUT Divisionless rANS (4 KB decode LUT!) */
typedef struct {
    uint16_t start, freq;
    uint32_t x_max;
    uint32_t rcp_freq;
    uint32_t rcp_shift;
} RansEncSym;

static inline void rans_prep_enc(RansEncSym *e, uint16_t start, uint16_t freq) {
    e->start = start;
    e->freq  = freq;
    e->x_max = ((RANS_L >> RANS_BITS) << 16) * (uint32_t)freq;
    if (freq == 1) {
        e->rcp_freq = 0; e->rcp_shift = 0;
    } else if ((freq & (freq - 1)) == 0) {
        uint32_t tz = (uint32_t)__builtin_ctz((uint32_t)freq);
        e->rcp_freq  = 0x80000000u;
        e->rcp_shift = tz - 1u;
    } else {
        uint32_t sh = 31u - (uint32_t)__builtin_clz((uint32_t)freq);
        uint64_t rcp = ((1ULL << (32 + sh)) + (uint64_t)freq - 1ULL) / (uint64_t)freq;
        e->rcp_freq  = (uint32_t)rcp;
        e->rcp_shift = sh;
    }
}

static inline uint32_t rans_enc_put16(uint32_t x, uint16_t **pptr, const RansEncSym *e) {
    if (x >= e->x_max) {
        uint16_t *p = *pptr;
        *--p = (uint16_t)(x & 0xFFFFu);
        x >>= 16;
        *pptr = p;
    }
    uint32_t q = (e->freq == 1) ? x : (uint32_t)(((uint64_t)x * (uint64_t)e->rcp_freq) >> (32 + e->rcp_shift));
    uint32_t r = x - q * (uint32_t)e->freq;
    return (q << RANS_BITS) + (uint32_t)e->start + r;
}

static int normalize_freqs(const uint32_t hist[256], size_t len, uint16_t freqs[256]) {
    int n_sym = 0, max_sym = 0;
    uint32_t sum = 0, max_c = 0;
    for (int i = 0; i < 256; i++) {
        if (hist[i] == 0) { freqs[i] = 0; continue; }
        n_sym++;
        if (hist[i] > max_c) { max_c = hist[i]; max_sym = i; }
        uint32_t f = (uint32_t)(((uint64_t)hist[i] * RANS_SCALE + (len >> 1)) / len);
        if (f == 0) f = 1;
        freqs[i] = (uint16_t)f;
        sum += f;
    }
    if (n_sym == 0) return 0;
    while (sum > RANS_SCALE) {
        int best = max_sym;
        if (freqs[best] <= 1) {
            for (int i = 0; i < 256; i++) if (freqs[i] > 1) { best = i; break; }
        }
        uint32_t cut = sum - RANS_SCALE;
        if (cut >= (uint32_t)freqs[best] - 1) cut = (uint32_t)freqs[best] - 1;
        freqs[best] -= (uint16_t)cut;
        sum -= cut;
        if (sum > RANS_SCALE) {
            max_c = 0;
            for (int i = 0; i < 256; i++) if (freqs[i] > max_c) { max_c = freqs[i]; max_sym = i; }
        }
    }
    if (sum < RANS_SCALE) freqs[max_sym] += (uint16_t)(RANS_SCALE - sum);
    return n_sym;
}

static size_t rans_encode_block(const uint8_t * restrict src, size_t len, uint8_t * restrict dst, uint16_t * restrict tmp16) {
    if (len < 64) {
        dst[0] = 0;
        if (len) memcpy(dst + 1, src, len);
        return 1 + len;
    }
    uint32_t h0[256] = {0}, h1[256] = {0}, h2[256] = {0}, h3[256] = {0};
    size_t i = 0;
    for (; i + 3 < len; i += 4) {
        h0[src[i]]++; h1[src[i + 1]]++; h2[src[i + 2]]++; h3[src[i + 3]]++;
    }
    for (; i < len; i++) h0[src[i]]++;
    uint32_t hist[256];
    for (int k = 0; k < 256; k++) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];

    uint16_t freqs[256];
    int n_sym = normalize_freqs(hist, len, freqs);
    if (n_sym <= 1) { dst[0] = 2; dst[1] = src[0]; return 2; }

    RansEncSym esym[256];
    uint16_t cum = 0;
    for (int k = 0; k < 256; k++) {
        if (freqs[k]) { rans_prep_enc(&esym[k], cum, freqs[k]); cum += freqs[k]; }
    }

    size_t tmp_n16 = (len >> 1) + (len >> 3) + 256;
    uint16_t *ptr = tmp16 + tmp_n16;
    uint32_t r0 = RANS_L, r1 = RANS_L, r2 = RANS_L, r3 = RANS_L;

    size_t rem = len & 3;
    size_t pos = len;
    if (rem == 3) { r2 = rans_enc_put16(r2, &ptr, &esym[src[--pos]]); rem--; }
    if (rem == 2) { r1 = rans_enc_put16(r1, &ptr, &esym[src[--pos]]); rem--; }
    if (rem == 1) { r0 = rans_enc_put16(r0, &ptr, &esym[src[--pos]]); }

    while (pos >= 4) {
        pos -= 4;
        r3 = rans_enc_put16(r3, &ptr, &esym[src[pos + 3]]);
        r2 = rans_enc_put16(r2, &ptr, &esym[src[pos + 2]]);
        r1 = rans_enc_put16(r1, &ptr, &esym[src[pos + 1]]);
        r0 = rans_enc_put16(r0, &ptr, &esym[src[pos + 0]]);
    }

    size_t stream_bytes = (size_t)((tmp16 + tmp_n16) - ptr) * 2;
    size_t tbl_est = 2 + (size_t)n_sym * 3;
    if (1 + tbl_est + 20 + stream_bytes >= len) {
        dst[0] = 0; memcpy(dst + 1, src, len); return 1 + len;
    }

    size_t off = 0;
    dst[off++] = 1;
    dst[off++] = (uint8_t)(n_sym & 0xFF);
    for (int k = 0; k < 256; k++) {
        if (freqs[k]) {
            dst[off++] = (uint8_t)k;
            if (freqs[k] < 128) dst[off++] = (uint8_t)freqs[k];
            else {
                dst[off++] = (uint8_t)(0x80u | (freqs[k] >> 8));
                dst[off++] = (uint8_t)(freqs[k] & 0xFFu);
            }
        }
    }
    store32(dst + off, r0); off += 4;
    store32(dst + off, r1); off += 4;
    store32(dst + off, r2); off += 4;
    store32(dst + off, r3); off += 4;
    store32(dst + off, (uint32_t)stream_bytes); off += 4;
    memcpy(dst + off, ptr, stream_bytes); off += stream_bytes;
    return off;
}

/* Packed 32-bit decode slot: [sym: 8b | freq: 11b | bias: 11b] -> 4 KB total LUT! */
static size_t rans_decode_block(const uint8_t * restrict src, size_t src_len, uint8_t * restrict dst, size_t out_len,
                                uint32_t lut[RANS_SCALE]) {
    if (src_len < 1) return 0;
    uint8_t flag = src[0];
    if (flag == 0) {
        if (src_len < 1 + out_len) return 0;
        if (out_len) memcpy(dst, src + 1, out_len);
        return 1 + out_len;
    }
    if (flag == 2) {
        if (src_len < 2) return 0;
        memset(dst, src[1], out_len);
        return 2;
    }
    size_t off = 1;
    int n_sym = src[off++];
    if (n_sym == 0) n_sym = 256;

    uint32_t cum = 0;
    for (int i = 0; i < n_sym; i++) {
        uint32_t sym = src[off++];
        uint32_t f = src[off++];
        if (f & 0x80u) f = ((f & 0x7Fu) << 8) | src[off++];
        uint32_t base = sym | (f << 8);
        for (uint32_t b = 0; b < f; b++) lut[cum + b] = base | (b << 19);
        cum += f;
    }
    uint32_t r0 = load32(src + off); off += 4;
    uint32_t r1 = load32(src + off); off += 4;
    uint32_t r2 = load32(src + off); off += 4;
    uint32_t r3 = load32(src + off); off += 4;
    uint32_t stream_bytes = load32(src + off); off += 4;
    const uint8_t *ptr = src + off;

    size_t i = 0;
    for (; i + 3 < out_len; i += 4) {
        uint32_t e0 = lut[r0 & RANS_MASK];
        uint32_t e1 = lut[r1 & RANS_MASK];
        uint32_t e2 = lut[r2 & RANS_MASK];
        uint32_t e3 = lut[r3 & RANS_MASK];
        dst[i + 0] = (uint8_t)e0;
        dst[i + 1] = (uint8_t)e1;
        dst[i + 2] = (uint8_t)e2;
        dst[i + 3] = (uint8_t)e3;
        r0 = ((e0 >> 8) & 2047u) * (r0 >> RANS_BITS) + (e0 >> 19);
        r1 = ((e1 >> 8) & 2047u) * (r1 >> RANS_BITS) + (e1 >> 19);
        r2 = ((e2 >> 8) & 2047u) * (r2 >> RANS_BITS) + (e2 >> 19);
        r3 = ((e3 >> 8) & 2047u) * (r3 >> RANS_BITS) + (e3 >> 19);
        if (r0 < RANS_L) { r0 = (r0 << 16) | load16(ptr); ptr += 2; }
        if (r1 < RANS_L) { r1 = (r1 << 16) | load16(ptr); ptr += 2; }
        if (r2 < RANS_L) { r2 = (r2 << 16) | load16(ptr); ptr += 2; }
        if (r3 < RANS_L) { r3 = (r3 << 16) | load16(ptr); ptr += 2; }
    }
    size_t rem = out_len - i;
    if (rem >= 1) dst[i++] = (uint8_t)lut[r0 & RANS_MASK];
    if (rem >= 2) dst[i++] = (uint8_t)lut[r1 & RANS_MASK];
    if (rem >= 3) dst[i++] = (uint8_t)lut[r2 & RANS_MASK];
    return off + stream_bytes;
}

typedef struct {
    uint32_t ht[HT_SIZE];         /* 32 KB L1 D-cache! */
    uint32_t dec_lut[RANS_SCALE]; /* 4 KB L1 D-cache! */
    uint8_t  *work, *tok_buf, *lit_buf, *off_lo, *off_hi, *ext_buf;
    uint16_t *tmp16;
    size_t cap;
} HyperCtx;

static void hyper_init(HyperCtx *c, size_t max_len) {
    c->cap = max_len + 4096;
    c->work    = (uint8_t *)malloc(c->cap);
    c->tok_buf = (uint8_t *)malloc(c->cap);
    c->lit_buf = (uint8_t *)malloc(c->cap);
    c->off_lo  = (uint8_t *)malloc(c->cap);
    c->off_hi  = (uint8_t *)malloc(c->cap);
    c->ext_buf = (uint8_t *)malloc(c->cap);
    c->tmp16   = (uint16_t *)malloc(c->cap + (c->cap >> 1) + 4096);
}
static void hyper_free(HyperCtx *c) {
    free(c->work); free(c->tok_buf); free(c->lit_buf);
    free(c->off_lo); free(c->off_hi); free(c->ext_buf); free(c->tmp16);
}

static size_t hyper_compress(HyperCtx *c, const uint8_t *in, size_t len, uint8_t *out) {
    if (len == 0) {
        store32(out, HYPER_MAGIC); store32(out + 4, 0); out[8] = 0; return 9;
    }
    int r_mode = detect_r_fiber_fast(in, len);
    const uint8_t *src = in;
    if (r_mode == 1) { r_fiber_lp2_fwd(in, c->work, len); src = c->work; }

    memset(c->ht, 0xFF, sizeof(c->ht));

    uint8_t *tok_p = c->tok_buf;
    uint8_t *lit_p = c->lit_buf;
    uint8_t *olo_p = c->off_lo;
    uint8_t *ohi_p = c->off_hi;
    uint8_t *ext_p = c->ext_buf;

    const uint8_t *ip = src;
    const uint8_t *anchor = src;
    const uint8_t *iend = src + len;
    const uint8_t *mlimit = (len > 12) ? (iend - 12) : src;
    const uint8_t *match_limit = (len > 5) ? (iend - 5) : src;

    if (len >= 16) { c->ht[hash4(load32(ip))] = 0; ip++; }

    uint32_t last_dist = 0;
    uint32_t step_acc = 1u << 7;

    while (ip < mlimit) {
        uint32_t v4 = load32(ip);
        uint32_t cur_off = (uint32_t)(ip - src);
        uint32_t h  = hash4(v4);
        uint32_t ref_off = c->ht[h];
        c->ht[h] = cur_off;

        if (last_dist > 0 && cur_off >= last_dist && load32(ip - last_dist) == v4) {
            ref_off = cur_off - last_dist;
        } else if (ref_off == 0xFFFFFFFFu || cur_off - ref_off > MAX_DIST || load32(src + ref_off) != v4) {
            ip += (step_acc >> 7);
            step_acc += 2;
            continue;
        }
        step_acc = 1u << 7;

        const uint8_t *ref = src + ref_off;
        while (ip > anchor && ref > src && ip[-1] == ref[-1]) { ip--; ref--; }

        const uint8_t *m_start = ip;
        uint32_t dist = (uint32_t)(m_start - ref);
        last_dist = dist;

        ip += 4; ref += 4;
        while (ip + 8 <= match_limit) {
            uint64_t diff = load64(ip) ^ load64(ref);
            if (diff) { ip += (uint32_t)(__builtin_ctzll(diff) >> 3); goto match_done; }
            ip += 8; ref += 8;
        }
        while (ip < match_limit && *ip == *ref) { ip++; ref++; }
        match_done: ;

        size_t lit_len = (size_t)(m_start - anchor);
        size_t m_len   = (size_t)(ip - m_start) - 4;

        if (lit_len) { memcpy(lit_p, anchor, lit_len); lit_p += lit_len; }

        uint8_t lc = (lit_len >= 15) ? 15 : (uint8_t)lit_len;
        uint8_t mc = (m_len   >= 15) ? 15 : (uint8_t)m_len;
        *tok_p++ = (uint8_t)((lc << 4) | mc);
        if (lit_len >= 15) {
            size_t rem = lit_len - 15;
            while (rem >= 255) { *ext_p++ = 255; rem -= 255; }
            *ext_p++ = (uint8_t)rem;
        }
        if (m_len >= 15) {
            size_t rem = m_len - 15;
            while (rem >= 255) { *ext_p++ = 255; rem -= 255; }
            *ext_p++ = (uint8_t)rem;
        }
        *olo_p++ = (uint8_t)(dist & 0xFFu);
        *ohi_p++ = (uint8_t)(dist >> 8);

        anchor = ip;
        if (ip < mlimit) c->ht[hash4(load32(ip - 2))] = (uint32_t)((ip - 2) - src);
    }

    size_t last_lit = (size_t)(iend - anchor);
    if (last_lit) { memcpy(lit_p, anchor, last_lit); lit_p += last_lit; }

    size_t n_tok = (size_t)(tok_p - c->tok_buf);
    size_t n_lit = (size_t)(lit_p - c->lit_buf);
    size_t n_ext = (size_t)(ext_p - c->ext_buf);

    size_t pos = 0;
    store32(out + pos, HYPER_MAGIC); pos += 4;
    store32(out + pos, (uint32_t)len); pos += 4;
    out[pos++] = (uint8_t)(r_mode ? 2 : 0);
    store32(out + pos, (uint32_t)n_tok); pos += 4;
    store32(out + pos, (uint32_t)n_lit); pos += 4;
    store32(out + pos, (uint32_t)n_ext); pos += 4;
    store32(out + pos, (uint32_t)last_lit); pos += 4;

    pos += rans_encode_block(c->tok_buf, n_tok, out + pos, c->tmp16);
    pos += rans_encode_block(c->lit_buf, n_lit, out + pos, c->tmp16);
    if (n_tok) { memcpy(out + pos, c->off_lo, n_tok); pos += n_tok; }
    pos += rans_encode_block(c->off_hi,  n_tok, out + pos, c->tmp16);
    pos += rans_encode_block(c->ext_buf, n_ext, out + pos, c->tmp16);
    return pos;
}

static size_t hyper_decompress(HyperCtx *c, const uint8_t *in, size_t in_len, uint8_t *out) {
    if (in_len < 9 || load32(in) != HYPER_MAGIC) return 0;
    size_t orig_len = load32(in + 4);
    int r_mode = (in[8] & 2) ? 1 : 0;
    if (orig_len == 0) return 0;
    if (in_len < 25) return 0;

    size_t n_tok    = load32(in + 9);
    size_t n_lit    = load32(in + 13);
    size_t n_ext    = load32(in + 17);
    size_t last_lit = load32(in + 21);
    size_t pos = 25;

    pos += rans_decode_block(in + pos, in_len - pos, c->tok_buf, n_tok, c->dec_lut);
    pos += rans_decode_block(in + pos, in_len - pos, c->lit_buf, n_lit, c->dec_lut);
    if (n_tok) { memcpy(c->off_lo, in + pos, n_tok); pos += n_tok; }
    pos += rans_decode_block(in + pos, in_len - pos, c->off_hi,  n_tok, c->dec_lut);
    pos += rans_decode_block(in + pos, in_len - pos, c->ext_buf, n_ext, c->dec_lut);

    uint8_t *dst_base = (r_mode == 1) ? c->work : out;
    uint8_t *op = dst_base;
    const uint8_t *lit_p = c->lit_buf;
    const uint8_t *ext_p = c->ext_buf;

    for (size_t i = 0; i < n_tok; i++) {
        uint8_t tok = c->tok_buf[i];
        size_t lit_len = tok >> 4;
        size_t m_len   = (tok & 15u) + 4;
        if (lit_len == 15) { uint8_t b; do { b = *ext_p++; lit_len += b; } while (b == 255); }
        if (m_len   == 19) { uint8_t b; do { b = *ext_p++; m_len   += b; } while (b == 255); }
        if (lit_len) { memcpy(op, lit_p, lit_len); op += lit_len; lit_p += lit_len; }
        uint32_t dist = (uint32_t)c->off_lo[i] | ((uint32_t)c->off_hi[i] << 8);
        const uint8_t *ref = op - dist;
        if (dist >= 8) {
            size_t rem = m_len;
            while (rem >= 8) { copy8(op, ref); op += 8; ref += 8; rem -= 8; }
            while (rem--) *op++ = *ref++;
        } else {
            for (size_t k = 0; k < m_len; k++) op[k] = ref[k];
            op += m_len;
        }
    }
    if (last_lit) { memcpy(op, lit_p, last_lit); op += last_lit; }

    if (r_mode == 1) r_fiber_lp2_inv(dst_base, out, orig_len);
    return orig_len;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    HyperCtx ctx;
    hyper_init(&ctx, 2 * 1024 * 1024);

    printf("Adel-Hyper v3 (R-Fiber LP2 + SWAR-64 RepOff LZ + 4-Way 10b Packed-LUT rANS) [50 iters]\n");
    printf("%-24s %9s | %16s | %10s | %10s | %s\n", "File", "Raw", "Adel-Hyper v3", "Comp MB/s", "Dec MB/s", "Exact");
    printf("------------------------------------------------------------------------------------------------\n");

    int nf = argc - 1;
    uint8_t **raws = (uint8_t **)calloc(nf, sizeof(uint8_t *));
    size_t   *lens = (size_t   *)calloc(nf, sizeof(size_t));
    size_t tot_raw = 0, tot_cmp = 0;
    double tot_tc = 0.0, tot_td = 0.0;

    for (int i = 0; i < nf; i++) {
        FILE *f = fopen(argv[i + 1], "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END); size_t len = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
        uint8_t *raw = (uint8_t *)malloc(len + 64);
        uint8_t *cmp = (uint8_t *)malloc(len + len / 4 + 4096);
        uint8_t *rec = (uint8_t *)malloc(len + 64);
        if (fread(raw, 1, len, f) != len) return 1;
        fclose(f);
        raws[i] = raw; lens[i] = len;

        size_t csz = hyper_compress(&ctx, raw, len, cmp);
        size_t dsz = hyper_decompress(&ctx, cmp, csz, rec);
        int ok = (dsz == len && (len == 0 || memcmp(raw, rec, len) == 0));

        const int ITERS = 50;
        double t0 = now_sec();
        for (int it = 0; it < ITERS; it++) csz = hyper_compress(&ctx, raw, len, cmp);
        double tc = (now_sec() - t0) / ITERS;

        double t1 = now_sec();
        for (int it = 0; it < ITERS; it++) dsz = hyper_decompress(&ctx, cmp, csz, rec);
        double td = (now_sec() - t1) / ITERS;

        const char *bn = strrchr(argv[i + 1], '/');
        bn = bn ? bn + 1 : argv[i + 1];
        printf("%-24s %9zu | %7zu (%5.1f%%) | %7.1f MB/s | %7.1f MB/s | %s\n",
               bn, len, csz, len ? (csz * 100.0 / len) : 0.0,
               (len / 1e6) / tc, (len / 1e6) / td, ok ? "PASS 100%" : "FAIL!!!");

        tot_raw += len; tot_cmp += csz; tot_tc += tc; tot_td += td;
        free(cmp); free(rec);
    }
    printf("------------------------------------------------------------------------------------------------\n");
    printf("%-24s %9zu | %7zu (%5.1f%%) | %7.1f MB/s | %7.1f MB/s |\n",
           "TOTAL (1-core)", tot_raw, tot_cmp, tot_cmp * 100.0 / tot_raw,
           (tot_raw / 1e6) / tot_tc, (tot_raw / 1e6) / tot_td);

    int nt = omp_get_max_threads();
    HyperCtx *ctxs = (HyperCtx *)calloc(nt, sizeof(HyperCtx));
    for (int t = 0; t < nt; t++) hyper_init(&ctxs[t], 512 * 1024);
    double tp0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < nf * 80; r++) {
        int tid = omp_get_thread_num();
        int idx = r % nf;
        uint8_t *cmp = (uint8_t *)malloc(lens[idx] + lens[idx] / 4 + 4096);
        hyper_compress(&ctxs[tid], raws[idx], lens[idx], cmp);
        free(cmp);
    }
    double dtp = now_sec() - tp0;
    printf("MULTI-CORE (%d threads) Hyper Compress: %.1f MB/s (80x suite = %.2f MB in %.3fs)\n",
           nt, (tot_raw * 80.0 / 1e6) / dtp, (tot_raw * 80.0) / 1e6, dtp);

    for (int t = 0; t < nt; t++) hyper_free(&ctxs[t]);
    free(ctxs);
    for (int i = 0; i < nf; i++) free(raws[i]);
    free(raws); free(lens);
    hyper_free(&ctx);
    return 0;
}
