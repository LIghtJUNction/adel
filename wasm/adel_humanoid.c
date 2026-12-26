/*
 * Adel-Tiny-Humanoid (2-Link Articulated Ankle+Hip Balance): Freestanding C99 -> WASM (wasm32)
 * ============================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~4 KB compiled .wasm!).
 * Loads 540-byte ADH1 1.58-bit base-3 packed ternary + SO(5)^5 neural controller
 * and simulates full coupled 2-link Lagrangian humanoid dynamics under audience shoves,
 * earthquakes (accelerating ground platform), and storm crosswinds!
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define D_IN        6
#define H1          15
#define H2          10
#define N_TRITS     500
#define N_PACKED    100
#define N_FLOATS    107
#define MODEL_BYTES (12 + N_PACKED + N_FLOATS * 4) /* 540 bytes! */

#define OFF_WU1 0
#define OFF_WV1 90
#define OFF_WU2 180
#define OFF_WV2 330
#define OFF_WO  480

#define M1       30.0f
#define M2       40.0f
#define L1       0.85f
#define LC1      0.45f
#define LC2      0.38f
#define I1_SEG   2.0f
#define I2_SEG   2.4f
#define GRAV     9.81f
#define TAU1_MAX 180.0f
#define TAU2_MAX 240.0f

static uint8_t model_buf[1024];
static int8_t  trits[N_TRITS];
static float   scales[5];
static float   bu1[15], bv1[15], V1[30];
static float   bu2[10], bv2[10], V2[20];
static float   bo[2];
static int32_t model_ready = 0;

/* Live state: [q1, q2, dq1, dq2, tau1, tau2, com_x, a_gnd_cur, push_f_cur, gnd_x_vis] */
static float sim_state[10];
/* Live env: [wind_N, quake_amp, deck_slope_rad] */
static float env_params[3] = { 0.0f, 0.0f, 0.0f };
static float push_force = 0.0f;
static int32_t push_ticks = 0;
static float sim_time = 0.0f;

static float act_z1_bilin[15];
static float act_z1_weyl[15];
static float act_z2_weyl[10];

/* Freestanding math */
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

static float fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    if (x >= 0.0f) { float e = fast_expf(-2.0f * x); return (1.0f - e) / (1.0f + e); }
    else           { float e = fast_expf(2.0f * x);  return (e - 1.0f) / (e + 1.0f); }
}

static void fast_sincosf(float x, float *so, float *co) {
    const float two_pi = 6.283185307f;
    const float inv_2pi = 0.159154943f;
    float k = (float)(int32_t)(x * inv_2pi + (x >= 0.0f ? 0.5f : -0.5f));
    x -= k * two_pi;
    float sgn_c = 1.0f;
    if (x > 1.57079633f)       { x = 3.14159265f - x; sgn_c = -1.0f; }
    else if (x < -1.57079633f) { x = -3.14159265f - x; sgn_c = -1.0f; }
    float x2 = x * x;
    *so = x * (1.0f - x2 * (0.16666667f - x2 * (0.008333334f - x2 * 0.0001984127f)));
    *co = sgn_c * (1.0f - x2 * (0.5f - x2 * (0.041666668f - x2 * 0.0013888889f)));
}

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v; v.u = read_u32_le(p); return v.f;
}

/* Pointer exports */
WASM_EXPORT uint8_t* get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float*   get_state_ptr(void)     { return sim_state; }
WASM_EXPORT float*   get_env_ptr(void)       { return env_params; }
WASM_EXPORT float*   get_z1_bilin_ptr(void)  { return act_z1_bilin; }
WASM_EXPORT float*   get_z1_weyl_ptr(void)   { return act_z1_weyl; }
WASM_EXPORT float*   get_z2_weyl_ptr(void)   { return act_z2_weyl; }

WASM_EXPORT int32_t init_model(int32_t len) {
    if (len < MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' ||
        model_buf[2] != 'H' || model_buf[3] != '1') return -2;
    if (read_u32_le(model_buf + 4) != N_TRITS ||
        read_u32_le(model_buf + 8) != N_FLOATS) return -3;

    const uint8_t *pk = model_buf + 12;
    int32_t idx = 0;
    for (int32_t b = 0; b < N_PACKED; b++) {
        uint32_t v = pk[b];
        for (int32_t j = 0; j < 5 && idx < N_TRITS; j++) {
            trits[idx++] = (int8_t)((int32_t)(v % 3u) - 1);
            v /= 3u;
        }
    }
    const uint8_t *fp = model_buf + 12 + N_PACKED;
    int32_t k = 0;
    for (int i = 0; i < 5;  i++) scales[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 15; i++) bu1[i]    = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 15; i++) bv1[i]    = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 30; i++) V1[i]     = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 10; i++) bu2[i]    = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 10; i++) bv2[i]    = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 20; i++) V2[i]     = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 2;  i++) bo[i]     = read_f32_le(fp + 4 * (k++));
    model_ready = 1;
    return 0;
}

static void adel_humanoid_policy(const float s[4], float *tau1, float *tau2) {
    if (!model_ready) { *tau1 = 0.0f; *tau2 = 0.0f; return; }
    float s1, c1, s2, c2;
    fast_sincosf(s[0], &s1, &c1);
    fast_sincosf(s[1], &s2, &c2);
    float inp[D_IN] = {
        s1, c1, s2, c2,
        clampf(s[2] * 0.25f, -2.5f, 2.5f), clampf(s[3] * 0.20f, -2.5f, 2.5f)
    };

    const int8_t *Wu1 = trits + OFF_WU1, *Wv1 = trits + OFF_WV1;
    for (int j = 0; j < H1; j++) {
        float au = 0.0f, av = 0.0f;
        for (int i = 0; i < D_IN; i++) {
            float v = inp[i];
            int8_t qu = Wu1[i * H1 + j], qv = Wv1[i * H1 + j];
            if (qu > 0) au += v; else if (qu < 0) au -= v;
            if (qv > 0) av += v; else if (qv < 0) av -= v;
        }
        float z = fast_tanhf(au * scales[0] + bu1[j]) * fast_tanhf(av * scales[1] + bv1[j]);
        act_z1_bilin[j] = z; act_z1_weyl[j] = z;
    }
    for (int blk = 0; blk < 3; blk++) {
        float *zb = act_z1_weyl + blk * 5;
        for (int k = 0; k < 2; k++) {
            const float *vk = V1 + (blk * 2 + k) * 5;
            float n2 = 1e-6f, dot = 0.0f;
            for (int d = 0; d < 5; d++) { n2 += vk[d] * vk[d]; dot += zb[d] * vk[d]; }
            float c = 2.0f * dot / n2;
            for (int d = 0; d < 5; d++) zb[d] -= c * vk[d];
        }
    }

    const int8_t *Wu2 = trits + OFF_WU2, *Wv2 = trits + OFF_WV2;
    for (int j = 0; j < H2; j++) {
        float au = 0.0f, av = 0.0f;
        for (int i = 0; i < H1; i++) {
            float v = act_z1_weyl[i];
            int8_t qu = Wu2[i * H2 + j], qv = Wv2[i * H2 + j];
            if (qu > 0) au += v; else if (qu < 0) au -= v;
            if (qv > 0) av += v; else if (qv < 0) av -= v;
        }
        float u = au * scales[2] + bu2[j]; if (u < 0.0f) u = 0.0f;
        act_z2_weyl[j] = u * fast_tanhf(av * scales[3] + bv2[j]);
    }
    for (int blk = 0; blk < 2; blk++) {
        float *zb = act_z2_weyl + blk * 5;
        for (int k = 0; k < 2; k++) {
            const float *vk = V2 + (blk * 2 + k) * 5;
            float n2 = 1e-6f, dot = 0.0f;
            for (int d = 0; d < 5; d++) { n2 += vk[d] * vk[d]; dot += zb[d] * vk[d]; }
            float c = 2.0f * dot / n2;
            for (int d = 0; d < 5; d++) zb[d] -= c * vk[d];
        }
    }

    const int8_t *Wo = trits + OFF_WO;
    float out[2];
    for (int o = 0; o < 2; o++) {
        float acc = 0.0f;
        for (int i = 0; i < H2; i++) {
            int8_t qo = Wo[i * 2 + o];
            if (qo > 0) acc += act_z2_weyl[i]; else if (qo < 0) acc -= act_z2_weyl[i];
        }
        out[o] = fast_tanhf(acc * scales[4] + bo[o]);
    }
    *tau1 = TAU1_MAX * out[0];
    *tau2 = TAU2_MAX * out[1];
}

/* Stiff Ankle-Only PD baseline (no coordinated hip-whip strategy -> falls on heavy shoves!) */
static void stiff_pd_policy(const float s[4], float *tau1, float *tau2) {
    *tau1 = clampf(-520.0f * s[0] - 90.0f * s[2], -TAU1_MAX, TAU1_MAX);
    *tau2 = clampf(-260.0f * s[1] - 40.0f * s[3], -TAU2_MAX, TAU2_MAX);
}

static void humanoid_deriv(const float s[4], float tau1, float tau2, float a_gnd, float F_torso, float ds[4]) {
    float q1 = s[0], q2 = s[1], dq1 = s[2], dq2 = s[3];
    float s1, c1, s2, c2, s12, c12;
    fast_sincosf(q1, &s1, &c1);
    fast_sincosf(q2, &s2, &c2);
    fast_sincosf(q1 + q2, &s12, &c12);

    float m11 = I1_SEG + I2_SEG + M1 * LC1 * LC1 + M2 * (L1 * L1 + LC2 * LC2 + 2.0f * L1 * LC2 * c2);
    float m12 = I2_SEG + M2 * (LC2 * LC2 + L1 * LC2 * c2);
    float m22 = I2_SEG + M2 * LC2 * LC2;

    float h = -M2 * L1 * LC2 * s2;
    float C1 = h * (2.0f * dq1 * dq2 + dq2 * dq2);
    float C2 = -h * dq1 * dq1;

    float G1 = -(M1 * LC1 + M2 * L1) * GRAV * s1 - M2 * LC2 * GRAV * s12;
    float G2 = -M2 * LC2 * GRAV * s12;

    float ext1 = F_torso * (L1 * c1 + LC2 * c12) - a_gnd * ((M1 * LC1 + M2 * L1) * c1 + M2 * LC2 * c12);
    float ext2 = F_torso * (LC2 * c12)           - a_gnd * (M2 * LC2 * c12);

    float hip_lim = 0.0f;
    if (q2 > 1.35f)  hip_lim = -400.0f * (q2 - 1.35f);
    if (q2 < -1.35f) hip_lim = -400.0f * (q2 + 1.35f);

    float rhs1 = tau1 + ext1 - C1 - G1 - 3.5f * dq1;
    float rhs2 = tau2 + ext2 + hip_lim - C2 - G2 - 3.0f * dq2;

    float det = m11 * m22 - m12 * m12;
    ds[0] = dq1; ds[1] = dq2;
    ds[2] = ( m22 * rhs1 - m12 * rhs2) / det;
    ds[3] = (-m12 * rhs1 + m11 * rhs2) / det;
}

static void rk4_sub(float s[4], float t1, float t2, float a_gnd, float F_torso, float dt) {
    float k1[4], k2[4], k3[4], k4[4], tmp[4];
    humanoid_deriv(s, t1, t2, a_gnd, F_torso, k1);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + 0.5f * dt * k1[i];
    humanoid_deriv(tmp, t1, t2, a_gnd, F_torso, k2);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + 0.5f * dt * k2[i];
    humanoid_deriv(tmp, t1, t2, a_gnd, F_torso, k3);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + dt * k3[i];
    humanoid_deriv(tmp, t1, t2, a_gnd, F_torso, k4);
    for (int i = 0; i < 4; i++) s[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
    /* Ground collision stop if fallen past +-1.48 rad */
    if (s[0] > 1.48f)  { s[0] = 1.48f;  if (s[2] > 0.0f) s[2] *= -0.15f; }
    if (s[0] < -1.48f) { s[0] = -1.48f; if (s[2] < 0.0f) s[2] *= -0.15f; }
}

WASM_EXPORT void set_state(float q1, float q2, float dq1, float dq2) {
    sim_state[0] = q1; sim_state[1] = q2; sim_state[2] = dq1; sim_state[3] = dq2;
    sim_state[4] = 0; sim_state[5] = 0; push_ticks = 0; push_force = 0;
}

WASM_EXPORT void apply_shove(float force_N, int32_t ticks) {
    push_force = force_N;
    push_ticks = ticks;
}

/* mode: 0=Adel 1.58b, 1=Stiff Ankle PD, 2=Power Off */
WASM_EXPORT void step_sim(int32_t mode, float dt) {
    sim_time += dt;
    float s1, c1, s2, c2;
    fast_sincosf(4.2f * sim_time, &s1, &c1);
    fast_sincosf(6.9f * sim_time, &s2, &c2);
    float qa = env_params[1];
    float a_gnd = qa * (2.6f * s1 + 1.5f * c2);
    /* Visual ground displacement (integral of sin/cos) */
    float gnd_x = qa * (-0.14f * s1 - 0.04f * c2);

    float f_cur = env_params[0];
    if (push_ticks > 0) { f_cur += push_force; push_ticks--; }
    /* Deck slope adds lateral gravity component to torso */
    float ss, cs; fast_sincosf(env_params[2], &ss, &cs);
    float a_eff = a_gnd - GRAV * ss;

    float t1 = 0.0f, t2 = 0.0f;
    if (mode == 0)      adel_humanoid_policy(sim_state, &t1, &t2);
    else if (mode == 1) stiff_pd_policy(sim_state, &t1, &t2);

    rk4_sub(sim_state, t1, t2, a_eff, f_cur, 0.5f * dt);
    rk4_sub(sim_state, t1, t2, a_eff, f_cur, 0.5f * dt);

    float sq1, cq1, sq12, cq12;
    fast_sincosf(sim_state[0], &sq1, &cq1);
    fast_sincosf(sim_state[0] + sim_state[1], &sq12, &cq12);
    float cx = (M1 * LC1 * sq1 + M2 * (L1 * sq1 + LC2 * sq12)) / (M1 + M2);

    sim_state[4] = t1; sim_state[5] = t2; sim_state[6] = cx;
    sim_state[7] = a_gnd; sim_state[8] = f_cur; sim_state[9] = gnd_x;
}

WASM_EXPORT float bench_policy(int32_t iters) {
    float acc = 0.0f, t1 = 0.0f, t2 = 0.0f;
    for (int32_t i = 0; i < iters; i++) {
        adel_humanoid_policy(sim_state, &t1, &t2);
        acc += t1 + t2;
    }
    return acc;
}
