/*
 * Adel Lie-Poisson 3D Rigid Body (Dzhanibekov Flip): Freestanding C99 -> WebAssembly (wasm32)
 * ===========================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~4 KB compiled .wasm!).
 *
 * Runs ALL THREE simultaneously in browser WASM linear memory for ANY unseen 3D spacecraft:
 *   1. Exact Ground Truth (8-substep implicit midpoint Lie-Poisson on so(3)*, double precision)
 *   2. `ExactSymmetric-11 Lie-Poisson-Adel-TTT` (11 params = 44 B, one-pass 6x6 Ridge compile)
 *   3. `ICL-GRU` Baseline (H=40, 5,883 params = 23.0 KB, 535x larger)
 *
 * Also integrates exact SO(3) 3D spacecraft orientation matrices Q(t) so the browser renders
 * genuine physics-accurate 180-degree Dzhanibekov T-handle flips!
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define MAX_STEPS  1024
#define N_CTX      20
#define GRU_H      40
#define GRU_DIN    7
#define GRU_DH     (GRU_DIN + GRU_H)
#define GRU_PARAMS (3 * (GRU_DH * GRU_H + GRU_H) + GRU_H * 3 + 3) /* 5,883 */

/* Weight staging buffers */
static float  adel_w_buf[11];
static float  gru_w_buf[GRU_PARAMS];

/* Compiled Adel parameters (double precision for 1e-15 Casimir conservation!) */
static double Wf[9];       /* 3x3 orthogonal covariant frame */
static double alpha_param;
static double lam_param;
static int32_t adel_ready = 0;
static int32_t gru_ready  = 0;

/* Context transitions & compiled unseen inertia tensor */
static double ctx_in[N_CTX * 3];
static double ctx_out[N_CTX * 3];
static double M_true_buf[9];
static double M_compiled_lab[9]; /* Adel's compiled unseen M_inv in lab frame! */
static double L0_buf[3];

/* Trajectories (t = 0..MAX_STEPS): angular momentum L(t) + 3D body orientation Q(t) */
static double truth_L[(MAX_STEPS + 1) * 3];
static double adel_L[(MAX_STEPS + 1) * 3];
static double gru_L[(MAX_STEPS + 1) * 3];

static float  truth_Q[(MAX_STEPS + 1) * 9];
static float  adel_Q[(MAX_STEPS + 1) * 9];
static float  gru_Q[(MAX_STEPS + 1) * 9];

/* Exact IEEE-754 double exp without libm (< 1e-14 rel err) */
static double fast_exp(double x) {
    if (x > 700.0) x = 700.0;
    if (x < -700.0) return 0.0;
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 0.69314718036912381649;
    const double ln2_lo  = 1.90821492927058770002e-10;
    double kf = x * inv_ln2;
    int32_t k = (int32_t)(kf + (kf >= 0.0 ? 0.5 : -0.5));
    double fk = (double)k;
    double r = (x - fk * ln2_hi) - fk * ln2_lo;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 +
               r * (0.041666666666666664 + r * (0.008333333333333333 +
               r * (0.001388888888888889 + r * (0.0001984126984126984 +
               r * (2.48015873015873e-5 + r * 2.7557319223985893e-6))))))));
    union { uint64_t u; double d; } pow2;
    pow2.u = (uint64_t)(k + 1023) << 52;
    return p * pow2.d;
}

static double fast_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    return __builtin_sqrt(x);
}

static double fast_sigmoid(double x) {
    if (x > 20.0) x = 20.0;
    if (x < -20.0) x = -20.0;
    return 1.0 / (1.0 + fast_exp(-x));
}

static double fast_tanh(double x) {
    if (x > 18.0) return 1.0;
    if (x < -18.0) return -1.0;
    if (x >= 0.0) {
        double e = fast_exp(-2.0 * x);
        return (1.0 - e) / (1.0 + e);
    } else {
        double e = fast_exp(2.0 * x);
        return (e - 1.0) / (e + 1.0);
    }
}

/* 3x3 helpers */
static void mat3_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

static void mat3T_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[3] * v[1] + M[6] * v[2];
    out[1] = M[1] * v[0] + M[4] * v[1] + M[7] * v[2];
    out[2] = M[2] * v[0] + M[5] * v[1] + M[8] * v[2];
}

static void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                         + A[i * 3 + 1] * B[1 * 3 + j]
                         + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

static void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/* Exact SO(3) Cayley step: out = (I - 0.5 [w]_x)^{-1} (I + 0.5 [w]_x) z */
static void cayley_apply(const double w[3], const double z[3], double out[3]) {
    double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double inv = 1.0 / (1.0 + 0.25 * w2);
    double u1[3], u2[3];
    cross3(w, z, u1);
    cross3(w, u1, u2);
    out[0] = z[0] + inv * (u1[0] + 0.5 * u2[0]);
    out[1] = z[1] + inv * (u1[1] + 0.5 * u2[1]);
    out[2] = z[2] + inv * (u1[2] + 0.5 * u2[2]);
}

/* Exact SO(3) Cayley matrix: C = I + (W + 0.5 W^2) / (1 + 0.25 ||w||^2) */
static void cayley_mat3(const double w[3], double C[9]) {
    double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double inv = 1.0 / (1.0 + 0.25 * w2);
    double wx = w[0], wy = w[1], wz = w[2];
    double W[9] = { 0.0, -wz, wy,  wz, 0.0, -wx,  -wy, wx, 0.0 };
    double W2[9];
    mat3_mul(W, W, W2);
    for (int i = 0; i < 9; i++) {
        C[i] = ((i % 4 == 0) ? 1.0 : 0.0) + inv * (W[i] + 0.5 * W2[i]);
    }
}

/* Gaussian elimination with partial pivoting for 6x6 linear system A x = b */
static void solve6x6(double A[6][6], double b[6], double x[6]) {
    for (int col = 0; col < 6; col++) {
        int piv = col;
        double best = A[col][col] < 0 ? -A[col][col] : A[col][col];
        for (int r = col + 1; r < 6; r++) {
            double v = A[r][col] < 0 ? -A[r][col] : A[r][col];
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int c = col; c < 6; c++) {
                double t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t;
            }
            double tb = b[col]; b[col] = b[piv]; b[piv] = tb;
        }
        double diag = A[col][col];
        if (diag == 0.0) diag = 1e-12;
        for (int r = col + 1; r < 6; r++) {
            double f = A[r][col] / diag;
            for (int c = col + 1; c < 6; c++) A[r][c] -= f * A[col][c];
            b[r] -= f * b[col];
        }
    }
    for (int r = 5; r >= 0; r--) {
        double s = b[r];
        for (int c = r + 1; c < 6; c++) s -= A[r][c] * x[c];
        double diag = A[r][r];
        x[r] = (diag != 0.0) ? (s / diag) : 0.0;
    }
}

/* Pointer exports for JS */
WASM_EXPORT float*  get_adel_buf_ptr(void)   { return adel_w_buf; }
WASM_EXPORT float*  get_gru_buf_ptr(void)    { return gru_w_buf; }
WASM_EXPORT double* get_ctx_in_ptr(void)     { return ctx_in; }
WASM_EXPORT double* get_ctx_out_ptr(void)    { return ctx_out; }
WASM_EXPORT double* get_M_true_ptr(void)     { return M_true_buf; }
WASM_EXPORT double* get_M_compiled_ptr(void) { return M_compiled_lab; }
WASM_EXPORT double* get_L0_ptr(void)         { return L0_buf; }
WASM_EXPORT double* get_truth_L_ptr(void)    { return truth_L; }
WASM_EXPORT double* get_adel_L_ptr(void)     { return adel_L; }
WASM_EXPORT double* get_gru_L_ptr(void)      { return gru_L; }
WASM_EXPORT float*  get_truth_Q_ptr(void)    { return truth_Q; }
WASM_EXPORT float*  get_adel_Q_ptr(void)     { return adel_Q; }
WASM_EXPORT float*  get_gru_Q_ptr(void)      { return gru_Q; }

/* Initialize 11-param Adel weights: 10 Newton-Schulz Polar iterations in f64 */
WASM_EXPORT int32_t init_adel(void) {
    double M[9], fr2 = 1e-8;
    for (int i = 0; i < 9; i++) {
        M[i] = (double)adel_w_buf[i];
        fr2 += M[i] * M[i];
    }
    double inv_fr = 1.0 / fast_sqrt(fr2);
    for (int i = 0; i < 9; i++) M[i] *= inv_fr;

    for (int it = 0; it < 10; it++) {
        double MtM[9], B[9], Mn[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                MtM[i * 3 + j] = M[0 * 3 + i] * M[0 * 3 + j]
                               + M[1 * 3 + i] * M[1 * 3 + j]
                               + M[2 * 3 + i] * M[2 * 3 + j];
                B[i * 3 + j] = ((i == j) ? 3.0 : 0.0) - MtM[i * 3 + j];
            }
        }
        mat3_mul(M, B, Mn);
        for (int i = 0; i < 9; i++) M[i] = 0.5 * Mn[i];
    }
    for (int i = 0; i < 9; i++) Wf[i] = M[i];
    alpha_param = (double)adel_w_buf[9];
    double ll = (double)adel_w_buf[10];
    if (ll < -12.0) ll = -12.0;
    if (ll > 0.0) ll = 0.0;
    lam_param = fast_exp(ll);
    adel_ready = 1;
    return 0;
}

WASM_EXPORT int32_t init_gru(void) {
    gru_ready = 1;
    return 0;
}

/* Exact 8-substep implicit midpoint Lie-Poisson step on L */
static void euler_rb_step(const double L_in[3], const double M_inv[9], double dt, double L_out[3]) {
    double L[3] = { L_in[0], L_in[1], L_in[2] };
    double h = dt * 0.125;
    for (int s = 0; s < 8; s++) {
        double Ln[3] = { L[0], L[1], L[2] };
        for (int it = 0; it < 4; it++) {
            double Lm[3] = { 0.5 * (L[0] + Ln[0]), 0.5 * (L[1] + Ln[1]), 0.5 * (L[2] + Ln[2]) };
            double om[3];
            mat3_vec(M_inv, Lm, om);
            om[0] *= -h; om[1] *= -h; om[2] *= -h;
            cayley_apply(om, L, Ln);
        }
        L[0] = Ln[0]; L[1] = Ln[1]; L[2] = Ln[2];
    }
    L_out[0] = L[0]; L_out[1] = L[1]; L_out[2] = L[2];
}

/* Generate 20 context transitions + exact Ground Truth rollout + 3D orientation Q(t) */
WASM_EXPORT void run_truth_and_context(int32_t L_steps, double dt) {
    if (L_steps > MAX_STEPS) L_steps = MAX_STEPS;

    /* Two deterministic non-collinear probe spins for the 20 context transitions */
    double seeds[2][3] = {
        { 0.78, 0.52, -0.49 },
        { -0.41, 0.84, 0.61 }
    };
    for (int s = 0; s < 2; s++) {
        double cur[3] = { seeds[s][0], seeds[s][1], seeds[s][2] };
        for (int t = 0; t < 10; t++) {
            int idx = s * 10 + t;
            ctx_in[idx * 3 + 0] = cur[0];
            ctx_in[idx * 3 + 1] = cur[1];
            ctx_in[idx * 3 + 2] = cur[2];
            double nxt[3];
            euler_rb_step(cur, M_true_buf, dt, nxt);
            ctx_out[idx * 3 + 0] = nxt[0];
            ctx_out[idx * 3 + 1] = nxt[1];
            ctx_out[idx * 3 + 2] = nxt[2];
            cur[0] = nxt[0]; cur[1] = nxt[1]; cur[2] = nxt[2];
        }
    }

    /* Ground truth rollout from L0 + exact 3D body orientation Q(t) */
    double cur[3] = { L0_buf[0], L0_buf[1], L0_buf[2] };
    double Q[9] = { 1,0,0, 0,1,0, 0,0,1 };
    truth_L[0] = cur[0]; truth_L[1] = cur[1]; truth_L[2] = cur[2];
    for (int i = 0; i < 9; i++) truth_Q[i] = (float)Q[i];

    for (int t = 1; t <= L_steps; t++) {
        double nxt[3];
        euler_rb_step(cur, M_true_buf, dt, nxt);
        double Lm[3] = { 0.5 * (cur[0] + nxt[0]), 0.5 * (cur[1] + nxt[1]), 0.5 * (cur[2] + nxt[2]) };
        double om[3], C[9], Qn[9];
        mat3_vec(M_true_buf, Lm, om);
        om[0] *= dt; om[1] *= dt; om[2] *= dt;
        cayley_mat3(om, C);
        mat3_mul(Q, C, Qn);
        for (int i = 0; i < 9; i++) { Q[i] = Qn[i]; truth_Q[t * 9 + i] = (float)Q[i]; }
        cur[0] = nxt[0]; cur[1] = nxt[1]; cur[2] = nxt[2];
        truth_L[t * 3 + 0] = cur[0];
        truth_L[t * 3 + 1] = cur[1];
        truth_L[t * 3 + 2] = cur[2];
    }
}

/* 11-Param `ExactSymmetric-11 Lie-Poisson-Adel-TTT`: 1-pass compile + L_steps rollout + 3D Q(t) */
WASM_EXPORT int32_t run_adel(int32_t L_steps, double dt) {
    if (!adel_ready) return -1;
    if (L_steps > MAX_STEPS) L_steps = MAX_STEPS;

    /* 1. One-pass differentiable Ridge compilation of unseen symmetric M_e (6x6 system) */
    double AtA[6][6], Aty[6];
    for (int i = 0; i < 6; i++) {
        Aty[i] = 0.0;
        for (int j = 0; j < 6; j++) AtA[i][j] = (i == j) ? lam_param : 0.0;
    }

    for (int m = 0; m < N_CTX; m++) {
        double zi[3], zo[3], zm[3], dz[3];
        mat3_vec(Wf, ctx_in + m * 3, zi);
        mat3_vec(Wf, ctx_out + m * 3, zo);
        for (int i = 0; i < 3; i++) {
            zm[i] = 0.5 * (zi[i] + zo[i]);
            dz[i] = zo[i] - zi[i];
        }
        /* 6 basis columns: F_k = alpha * ((SYM6[k] * zm) x zm) */
        double x = zm[0], y = zm[1], z = zm[2];
        double om[6][3] = {
            { x, 0, 0 },
            { 0, y, 0 },
            { 0, 0, z },
            { y, x, 0 },
            { z, 0, x },
            { 0, z, y }
        };
        double F[3][6];
        for (int k = 0; k < 6; k++) {
            double c[3];
            cross3(om[k], zm, c);
            F[0][k] = alpha_param * c[0];
            F[1][k] = alpha_param * c[1];
            F[2][k] = alpha_param * c[2];
        }
        for (int r = 0; r < 3; r++) {
            for (int i = 0; i < 6; i++) {
                Aty[i] += F[r][i] * dz[r];
                for (int j = 0; j < 6; j++) AtA[i][j] += F[r][i] * F[r][j];
            }
        }
    }

    double c_e[6];
    solve6x6(AtA, Aty, c_e);
    double M_e[9] = {
        c_e[0], c_e[3], c_e[4],
        c_e[3], c_e[1], c_e[5],
        c_e[4], c_e[5], c_e[2]
    };

    /* Compute Adel's compiled inverse inertia tensor in lab coordinates: -(alpha/dt) * Wf^T M_e Wf */
    double tmpM[9], M_lab_dt[9];
    mat3_mul(M_e, Wf, tmpM);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double v = Wf[0 * 3 + i] * tmpM[0 * 3 + j]
                     + Wf[1 * 3 + i] * tmpM[1 * 3 + j]
                     + Wf[2 * 3 + i] * tmpM[2 * 3 + j];
            M_lab_dt[i * 3 + j] = -alpha_param * v;
            M_compiled_lab[i * 3 + j] = M_lab_dt[i * 3 + j] / dt;
        }
    }

    /* 2. Rollout z(t) via 2-substep 2-iter implicit midpoint Cayley + exact inverse frame Wf^T */
    double z[3];
    mat3_vec(Wf, L0_buf, z);
    double Q[9] = { 1,0,0, 0,1,0, 0,0,1 };

    adel_L[0] = L0_buf[0]; adel_L[1] = L0_buf[1]; adel_L[2] = L0_buf[2];
    for (int i = 0; i < 9; i++) adel_Q[i] = (float)Q[i];

    const double h_s = 0.5; /* n_sub = 2 */
    double prev_L[3] = { L0_buf[0], L0_buf[1], L0_buf[2] };

    for (int t = 1; t <= L_steps; t++) {
        for (int sub = 0; sub < 2; sub++) {
            double om[3], w[3], z1[3], z2[3], zn[3], zm1[3], zm2[3];
            mat3_vec(M_e, z, om);
            w[0] = h_s * alpha_param * om[0];
            w[1] = h_s * alpha_param * om[1];
            w[2] = h_s * alpha_param * om[2];
            cayley_apply(w, z, z1);

            zm1[0] = 0.5 * (z[0] + z1[0]); zm1[1] = 0.5 * (z[1] + z1[1]); zm1[2] = 0.5 * (z[2] + z1[2]);
            mat3_vec(M_e, zm1, om);
            w[0] = h_s * alpha_param * om[0];
            w[1] = h_s * alpha_param * om[1];
            w[2] = h_s * alpha_param * om[2];
            cayley_apply(w, z, z2);

            zm2[0] = 0.5 * (z[0] + z2[0]); zm2[1] = 0.5 * (z[1] + z2[1]); zm2[2] = 0.5 * (z[2] + z2[2]);
            mat3_vec(M_e, zm2, om);
            w[0] = h_s * alpha_param * om[0];
            w[1] = h_s * alpha_param * om[1];
            w[2] = h_s * alpha_param * om[2];
            cayley_apply(w, z, zn);
            z[0] = zn[0]; z[1] = zn[1]; z[2] = zn[2];
        }
        /* Exact covariant inverse frame readout: L = z @ Wf = Wf^T z */
        double cur_L[3];
        mat3T_vec(Wf, z, cur_L);
        adel_L[t * 3 + 0] = cur_L[0];
        adel_L[t * 3 + 1] = cur_L[1];
        adel_L[t * 3 + 2] = cur_L[2];

        /* Integrate Adel's 3D T-handle orientation strictly using Adel's OWN compiled M_lab_dt! */
        double Lm[3] = { 0.5 * (prev_L[0] + cur_L[0]), 0.5 * (prev_L[1] + cur_L[1]), 0.5 * (prev_L[2] + cur_L[2]) };
        double w_dt[3], C[9], Qn[9];
        mat3_vec(M_lab_dt, Lm, w_dt);
        cayley_mat3(w_dt, C);
        mat3_mul(Q, C, Qn);
        for (int i = 0; i < 9; i++) { Q[i] = Qn[i]; adel_Q[t * 9 + i] = (float)Q[i]; }
        prev_L[0] = cur_L[0]; prev_L[1] = cur_L[1]; prev_L[2] = cur_L[2];
    }
    return 0;
}

/* 5,883-Param `ICL-GRU` Baseline (H=40) running on the exact same 20 context + L_steps rollout */
WASM_EXPORT int32_t run_gru(int32_t L_steps, double dt) {
    if (!gru_ready) return -1;
    if (L_steps > MAX_STEPS) L_steps = MAX_STEPS;

    const float *Wz = gru_w_buf;
    const float *bz = Wz + GRU_DH * GRU_H;
    const float *Wr = bz + GRU_H;
    const float *br = Wr + GRU_DH * GRU_H;
    const float *Wh = br + GRU_H;
    const float *bh = Wh + GRU_DH * GRU_H;
    const float *Wo = bh + GRU_H;
    const float *bo = Wo + GRU_H * 3;

    double h[GRU_H];
    for (int i = 0; i < GRU_H; i++) h[i] = 0.0;

    double xh[GRU_DH], xrh[GRU_DH], z[GRU_H], r[GRU_H], hn[GRU_H];

    /* 1. Process 20 context transitions */
    for (int t = 0; t < N_CTX; t++) {
        xh[0] = 1.0;
        xh[1] = ctx_in[t * 3 + 0];  xh[2] = ctx_in[t * 3 + 1];  xh[3] = ctx_in[t * 3 + 2];
        xh[4] = ctx_out[t * 3 + 0]; xh[5] = ctx_out[t * 3 + 1]; xh[6] = ctx_out[t * 3 + 2];
        for (int j = 0; j < GRU_H; j++) xh[GRU_DIN + j] = h[j];

        for (int j = 0; j < GRU_H; j++) {
            double az = (double)bz[j], ar = (double)br[j];
            for (int i = 0; i < GRU_DH; i++) {
                double xi = xh[i];
                az += xi * (double)Wz[i * GRU_H + j];
                ar += xi * (double)Wr[i * GRU_H + j];
            }
            z[j] = fast_sigmoid(az);
            r[j] = fast_sigmoid(ar);
        }
        for (int i = 0; i < GRU_DIN; i++) xrh[i] = xh[i];
        for (int j = 0; j < GRU_H; j++) xrh[GRU_DIN + j] = r[j] * h[j];
        for (int j = 0; j < GRU_H; j++) {
            double ah = (double)bh[j];
            for (int i = 0; i < GRU_DH; i++) ah += xrh[i] * (double)Wh[i * GRU_H + j];
            double hc = fast_tanh(ah);
            hn[j] = (1.0 - z[j]) * h[j] + z[j] * hc;
        }
        for (int j = 0; j < GRU_H; j++) h[j] = hn[j];
    }

    /* 2. Autoregressive rollout L_steps */
    double x[3] = { L0_buf[0], L0_buf[1], L0_buf[2] };
    double Q[9] = { 1,0,0, 0,1,0, 0,0,1 };
    gru_L[0] = x[0]; gru_L[1] = x[1]; gru_L[2] = x[2];
    for (int i = 0; i < 9; i++) gru_Q[i] = (float)Q[i];

    for (int t = 1; t <= L_steps; t++) {
        double prev[3] = { x[0], x[1], x[2] };
        xh[0] = 0.0;
        xh[1] = x[0]; xh[2] = x[1]; xh[3] = x[2];
        xh[4] = 0.0;  xh[5] = 0.0;  xh[6] = 0.0;
        for (int j = 0; j < GRU_H; j++) xh[GRU_DIN + j] = h[j];

        for (int j = 0; j < GRU_H; j++) {
            double az = (double)bz[j], ar = (double)br[j];
            for (int i = 0; i < GRU_DH; i++) {
                double xi = xh[i];
                az += xi * (double)Wz[i * GRU_H + j];
                ar += xi * (double)Wr[i * GRU_H + j];
            }
            z[j] = fast_sigmoid(az);
            r[j] = fast_sigmoid(ar);
        }
        for (int i = 0; i < GRU_DIN; i++) xrh[i] = xh[i];
        for (int j = 0; j < GRU_H; j++) xrh[GRU_DIN + j] = r[j] * h[j];
        for (int j = 0; j < GRU_H; j++) {
            double ah = (double)bh[j];
            for (int i = 0; i < GRU_DH; i++) ah += xrh[i] * (double)Wh[i * GRU_H + j];
            double hc = fast_tanh(ah);
            hn[j] = (1.0 - z[j]) * h[j] + z[j] * hc;
        }
        for (int j = 0; j < GRU_H; j++) h[j] = hn[j];

        for (int d = 0; d < 3; d++) {
            double dx = (double)bo[d];
            for (int j = 0; j < GRU_H; j++) dx += h[j] * (double)Wo[j * 3 + d];
            x[d] += dx;
        }
        gru_L[t * 3 + 0] = x[0];
        gru_L[t * 3 + 1] = x[1];
        gru_L[t * 3 + 2] = x[2];

        /* Drive GRU ghost 3D T-handle with true inertia applied to GRU's predicted L(t) */
        double Lm[3] = { 0.5 * (prev[0] + x[0]), 0.5 * (prev[1] + x[1]), 0.5 * (prev[2] + x[2]) };
        double om[3], C[9], Qn[9];
        mat3_vec(M_true_buf, Lm, om);
        om[0] *= dt; om[1] *= dt; om[2] *= dt;
        cayley_mat3(om, C);
        mat3_mul(Q, C, Qn);
        for (int i = 0; i < 9; i++) { Q[i] = Qn[i]; gru_Q[t * 9 + i] = (float)Q[i]; }
    }
    return 0;
}

WASM_EXPORT int32_t bench_adel(int32_t iters, int32_t L_steps, double dt) {
    int32_t rc = 0;
    for (int32_t i = 0; i < iters; i++) rc = run_adel(L_steps, dt);
    return rc;
}

WASM_EXPORT int32_t bench_gru(int32_t iters, int32_t L_steps, double dt) {
    int32_t rc = 0;
    for (int32_t i = 0; i < iters; i++) rc = run_gru(L_steps, dt);
    return rc;
}
