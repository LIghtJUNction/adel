/*
 * adel_neon.c — Native C99 + ARM64 NEON SIMD Inference Engine for Adel
 * =====================================================================
 * Zero external dependencies. Compiles cleanly on aarch64 / x86_64 with:
 *   gcc -O3 -march=native -shared -fPIC adel_neon.c -o libadel_neon.so -lm
 *
 * Implements 4 hardware-verified kernels for C99-vs-C99 benchmarking up to L = 1,048,576:
 *   1. adel_block_scan_f32:   Full Adel recurrent block (Odd-Block d=5 Weyl [B=8, K=2] +
 *                             S=8 Shift-Tensor Stack [d_s=4] + Exact-Zero Delta Memory [H=2, 8x8])
 *                             with ARM64 NEON SIMD inner loops & O(1) constant state (816 bytes).
 *   2. b4_int_weyl_scan_i32:  Pure-integer zero-multiplication B4/D4 Weyl-root core
 *                             (75-byte operator table, 0 mults, 0 floats, 0 drift).
 *   3. padic_4byte_ball_lookup: Exact 4-byte non-Archimedean p-adic ultrametric ball lookup.
 *   4. causal_attn_f32:       FP32 causal multi-head attention baseline (D=64, H=4) for fair C99 comparison.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

/* 1. Adel Recurrent Block — 816 bytes total recurrent state */
void adel_block_scan_f32(
    int L,
    const float *restrict v_refs,   /* (L, 8, 2, 5) reflection vectors */
    const float *restrict rst,      /* (L, 8) exact-zero reset gate in [0, 1] */
    const float *restrict z0_w,     /* (8, 5) unit initial Weyl state */
    const float *restrict p_op,     /* (L, 3) stack ops [stay, push, pop] */
    const float *restrict u_push,   /* (L, 4) stack push payload */
    const float *restrict c_step,   /* (L, 4) stack stay update */
    const float *restrict k_hat,    /* (L, 2, 8) unit keys */
    const float *restrict q_hat,    /* (L, 2, 8) unit queries */
    const float *restrict v_val,    /* (L, 2, 8) values */
    const float *restrict beta,     /* (L, 2) exact-zero write gate */
    float *restrict out_last        /* (60,) final step state output */
) {
    float z_w[8][5];
    memcpy(z_w, z0_w, sizeof(z_w));

    float M_st[8][4];
    float ctx[4];
    memset(M_st, 0, sizeof(M_st));
    memset(ctx, 0, sizeof(ctx));

    float M_kv[2][8][8];
    memset(M_kv, 0, sizeof(M_kv));

    float r_kv[2][8];
    memset(r_kv, 0, sizeof(r_kv));

    for (int t = 0; t < L; t++) {
        /* Fiber A: Odd-Block d=5 Continuous Weyl (B=8, K=2 Householder reflections) */
        const float *vr_t = v_refs + (size_t)t * 80;
        const float *rt_t = rst + (size_t)t * 8;
        for (int b = 0; b < 8; b++) {
            float *zb = z_w[b];
            for (int rk = 0; rk < 2; rk++) {
                const float *vk = vr_t + b * 10 + rk * 5;
#if USE_NEON
                float32x4_t v4 = vld1q_f32(vk);
                float32x4_t z4 = vld1q_f32(zb);
                float den = vaddvq_f32(vmulq_f32(v4, v4)) + vk[4] * vk[4] + 1e-6f;
                float dot = vaddvq_f32(vmulq_f32(z4, v4)) + zb[4] * vk[4];
                float c = (2.0f * dot) / den;
                float32x4_t c4 = vdupq_n_f32(-c);
                z4 = vfmaq_f32(z4, c4, v4);
                vst1q_f32(zb, z4);
                zb[4] -= c * vk[4];
#else
                float den = 1e-6f, dot = 0.0f;
                for (int i = 0; i < 5; i++) { den += vk[i] * vk[i]; dot += zb[i] * vk[i]; }
                float c = (2.0f * dot) / den;
                for (int i = 0; i < 5; i++) zb[i] -= c * vk[i];
#endif
            }
            float r_b = rt_t[b];
            if (r_b > 0.0f) {
                float omr = 1.0f - r_b;
                const float *z0b = z0_w + b * 5;
                for (int i = 0; i < 5; i++) zb[i] = omr * zb[i] + r_b * z0b[i];
            }
        }

        /* Fiber B: S=8 Shift-Tensor Stack (d_s=4) */
        const float *po = p_op + (size_t)t * 3;
        float ps = po[0], ppu = po[1], ppo = po[2];
        const float *up = u_push + (size_t)t * 4;
        const float *cs = c_step + (size_t)t * 4;

        float top_old[4];
        memcpy(top_old, M_st[0], sizeof(top_old));
        float M_new[8][4];
#if USE_NEON
        float32x4_t vps = vdupq_n_f32(ps), vpu = vdupq_n_f32(ppu), vpo = vdupq_n_f32(ppo);
        for (int s = 0; s < 8; s++) {
            float32x4_t m_cur = vld1q_f32(M_st[s]);
            float32x4_t m_push = (s == 0) ? vld1q_f32(ctx) : vld1q_f32(M_st[s - 1]);
            float32x4_t m_pop = (s == 7) ? vdupq_n_f32(0.0f) : vld1q_f32(M_st[s + 1]);
            float32x4_t mn = vfmaq_f32(vfmaq_f32(vmulq_f32(vps, m_cur), vpu, m_push), vpo, m_pop);
            vst1q_f32(M_new[s], mn);
        }
        float32x4_t cn = vfmaq_f32(vfmaq_f32(vmulq_f32(vps, vld1q_f32(cs)), vpu, vld1q_f32(up)), vpo, vld1q_f32(top_old));
        vst1q_f32(ctx, cn);
#else
        for (int s = 0; s < 8; s++) {
            for (int i = 0; i < 4; i++) {
                float mp = (s == 0) ? ctx[i] : M_st[s - 1][i];
                float mpo = (s == 7) ? 0.0f : M_st[s + 1][i];
                M_new[s][i] = ps * M_st[s][i] + ppu * mp + ppo * mpo;
            }
        }
        for (int i = 0; i < 4; i++) ctx[i] = ps * cs[i] + ppu * up[i] + ppo * top_old[i];
#endif
        memcpy(M_st, M_new, sizeof(M_st));

        /* Fiber C: Exact-Zero Gated Delta Fast-Weight Memory (H=2, 8x8) */
        const float *kt = k_hat + (size_t)t * 16;
        const float *qt = q_hat + (size_t)t * 16;
        const float *vt = v_val + (size_t)t * 16;
        const float *bt = beta + (size_t)t * 2;
        for (int h = 0; h < 2; h++) {
            float bh = bt[h];
            const float *kh = kt + h * 8;
            const float *qh = qt + h * 8;
            const float *vh = vt + h * 8;
            if (bh > 0.0f) {
#if USE_NEON
                float32x4_t k0 = vld1q_f32(kh), k1 = vld1q_f32(kh + 4);
                for (int r = 0; r < 8; r++) {
                    float *mr = M_kv[h][r];
                    float32x4_t m0 = vld1q_f32(mr), m1 = vld1q_f32(mr + 4);
                    float mk = vaddvq_f32(vfmaq_f32(vmulq_f32(m0, k0), m1, k1));
                    float e = bh * (vh[r] - mk);
                    float32x4_t e4 = vdupq_n_f32(e);
                    vst1q_f32(mr, vfmaq_f32(m0, e4, k0));
                    vst1q_f32(mr + 4, vfmaq_f32(m1, e4, k1));
                }
#else
                for (int r = 0; r < 8; r++) {
                    float mk = 0.0f;
                    for (int c = 0; c < 8; c++) mk += M_kv[h][r][c] * kh[c];
                    float e = bh * (vh[r] - mk);
                    for (int c = 0; c < 8; c++) M_kv[h][r][c] += e * kh[c];
                }
#endif
            }
#if USE_NEON
            float32x4_t q0 = vld1q_f32(qh), q1 = vld1q_f32(qh + 4);
            for (int r = 0; r < 8; r++) {
                float *mr = M_kv[h][r];
                r_kv[h][r] = vaddvq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(mr), q0), vld1q_f32(mr + 4), q1));
            }
#else
            for (int r = 0; r < 8; r++) {
                float acc = 0.0f;
                for (int c = 0; c < 8; c++) acc += M_kv[h][r][c] * qh[c];
                r_kv[h][r] = acc;
            }
#endif
        }
    }

    memcpy(out_last, z_w, 40 * sizeof(float));
    memcpy(out_last + 40, ctx, 4 * sizeof(float));
    memcpy(out_last + 44, r_kv, 16 * sizeof(float));
}

/* 2. Pure-Integer Zero-Multiplication B4/D4 Weyl-Root Core */
void b4_int_weyl_scan_i32(
    int L,
    const uint8_t *restrict tokens,
    const uint8_t *restrict perm_tbl,
    const int8_t  *restrict sgn_tbl,
    const int32_t *restrict z0,
    int32_t *restrict z_out
) {
    int32_t z[8][4];
    int32_t zn[8][4];
    memcpy(z, z0, sizeof(z));

    for (int t = 0; t < L; t++) {
        int tok = tokens[t];
        const uint8_t *pt = perm_tbl + tok * 32;
        const int8_t  *st = sgn_tbl  + tok * 32;
        for (int b = 0; b < 8; b++) {
            const uint8_t *pb = pt + b * 4;
            const int8_t  *sb = st + b * 4;
            const int32_t *zb = z[b];
            int32_t *znb = zn[b];
            int32_t v0 = zb[pb[0]]; znb[0] = (sb[0] < 0) ? -v0 : v0;
            int32_t v1 = zb[pb[1]]; znb[1] = (sb[1] < 0) ? -v1 : v1;
            int32_t v2 = zb[pb[2]]; znb[2] = (sb[2] < 0) ? -v2 : v2;
            int32_t v3 = zb[pb[3]]; znb[3] = (sb[3] < 0) ? -v3 : v3;
        }
        memcpy(z, zn, sizeof(z));
    }
    memcpy(z_out, z, sizeof(z));
}

/* 3. Exact 4-Byte Non-Archimedean p-adic Ultrametric Ball Lookup */
int padic_4byte_ball_lookup(
    int K_mem,
    int D_depth,
    const uint8_t *restrict q_path,
    const uint8_t *restrict m_paths,
    const uint8_t *restrict compat_lut,
    const uint8_t *restrict spec_lut
) {
    int best_k = 0;
    int best_val = -1;
    for (int k = 0; k < K_mem; k++) {
        const uint8_t *mk = m_paths + (size_t)k * D_depth;
        int in_ball = 1;
        int val_p = 0;
        for (int l = 0; l < D_depth; l++) {
            uint8_t idx = (uint8_t)((q_path[l] << 2) | mk[l]);
            if (!compat_lut[idx]) { in_ball = 0; break; }
            val_p += spec_lut[idx];
        }
        if (in_ball && val_p > best_val) {
            best_val = val_p;
            best_k = k;
        }
    }
    return best_k;
}

/* 4. C99 + NEON Baseline: FP32 Causal Multi-Head Attention (D=64, H=4, dh=16) */
void causal_attn_f32(
    int L,
    const float *restrict Q,
    const float *restrict K,
    const float *restrict V,
    float *restrict O
) {
    const float inv_sq = 0.25f;
    float *scores = (float *)malloc((size_t)L * sizeof(float));
    if (!scores) return;

    for (int h = 0; h < 4; h++) {
        const float *Qh = Q + (size_t)h * L * 16;
        const float *Kh = K + (size_t)h * L * 16;
        const float *Vh = V + (size_t)h * L * 16;
        float *Oh = O + (size_t)h * L * 16;

        for (int i = 0; i < L; i++) {
            const float *qi = Qh + (size_t)i * 16;
            float max_s = -1e30f;
            for (int j = 0; j <= i; j++) {
                const float *kj = Kh + (size_t)j * 16;
#if USE_NEON
                float32x4_t acc = vmulq_f32(vld1q_f32(qi), vld1q_f32(kj));
                acc = vfmaq_f32(acc, vld1q_f32(qi + 4), vld1q_f32(kj + 4));
                acc = vfmaq_f32(acc, vld1q_f32(qi + 8), vld1q_f32(kj + 8));
                acc = vfmaq_f32(acc, vld1q_f32(qi + 12), vld1q_f32(kj + 12));
                float s = vaddvq_f32(acc) * inv_sq;
#else
                float s = 0.0f;
                for (int d = 0; d < 16; d++) s += qi[d] * kj[d];
                s *= inv_sq;
#endif
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int j = 0; j <= i; j++) {
                float e = expf(scores[j] - max_s);
                scores[j] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            float *oi = Oh + (size_t)i * 16;
#if USE_NEON
            float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f), o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
            for (int j = 0; j <= i; j++) {
                float32x4_t w = vdupq_n_f32(scores[j] * inv_sum);
                const float *vj = Vh + (size_t)j * 16;
                o0 = vfmaq_f32(o0, w, vld1q_f32(vj));
                o1 = vfmaq_f32(o1, w, vld1q_f32(vj + 4));
                o2 = vfmaq_f32(o2, w, vld1q_f32(vj + 8));
                o3 = vfmaq_f32(o3, w, vld1q_f32(vj + 12));
            }
            vst1q_f32(oi, o0); vst1q_f32(oi + 4, o1); vst1q_f32(oi + 8, o2); vst1q_f32(oi + 12, o3);
#else
            memset(oi, 0, 16 * sizeof(float));
            for (int j = 0; j <= i; j++) {
                float w = scores[j] * inv_sum;
                const float *vj = Vh + (size_t)j * 16;
                for (int d = 0; d < 16; d++) oi[d] += w * vj[d];
            }
#endif
        }
    }
    free(scores);
}
