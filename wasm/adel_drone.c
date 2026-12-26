/*
 * Adel-Tiny-Quad (2D Quadrotor Drone): Freestanding C99 -> WebAssembly (wasm32)
 * =============================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~4 KB compiled .wasm!).
 * Loads 546-byte ADQ1 1.58-bit base-3 packed ternary + SO(5)^5 neural controller
 * and runs exact nonlinear RK4 quadrotor physics under live wind, turbulence,
 * payload mass shifts, rotor damage, and interactive audience slaps!
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define D_IN        7
#define H1          15
#define H2          10
#define N_TRITS     530
#define N_PACKED    106
#define N_FLOATS    107
#define MODEL_BYTES (12 + N_PACKED + N_FLOATS * 4) /* 546 bytes! */

#define OFF_WU1 0
#define OFF_WV1 105
#define OFF_WU2 210
#define OFF_WV2 360
#define OFF_WO  510

#define T_MAX   11.0f
#define ARM_L   0.25f

static uint8_t model_buf[1024];
static int8_t  trits[N_TRITS];
static float   scales[5];
static float   bu1[15], bv1[15], V1[30];
static float   bu2[10], bv2[10], V2[20];
static float   bo[2];
static int32_t model_ready = 0;

/* Live state: [x, z, vx, vz, phi, omega, tL, tR, wx_cur, wz_cur] */
static float sim_state[10];
/* Live target & env: [tx, tz, mass, wind_x, turb_amp, dmg_L, g] */
static float env_params[7] = { 0.0f, 1.8f, 1.0f, 0.0f, 0.0f, 1.0f, 9.81f };
static float sim_time = 0.0f;

/* Live neural activations for browser visualizer */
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

static float fast_sigmoidf(float x) {
    if (x > 12.0f) return 1.0f;
    if (x < -12.0f) return 0.0f;
    return 1.0f / (1.0f + fast_expf(-x));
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
        model_buf[2] != 'Q' || model_buf[3] != '1') return -2;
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

static void adel_quad_policy(const float s[6], float tx, float tz, float *tL, float *tR) {
    if (!model_ready) { *tL = 0.0f; *tR = 0.0f; return; }
    float sp, cp;
    fast_sincosf(s[4], &sp, &cp);
    float inp[D_IN] = {
        clampf((tx - s[0]) * 0.4f, -1.5f, 1.5f),
        clampf((tz - s[1]) * 0.5f, -1.5f, 1.5f),
        clampf(s[2] * 0.25f, -2.0f, 2.0f),
        clampf(s[3] * 0.25f, -2.0f, 2.0f),
        sp, cp, clampf(s[5] * 0.16f, -2.0f, 2.0f)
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
        out[o] = T_MAX * fast_sigmoidf(acc * scales[4] + bo[o]);
    }
    *tL = out[0]; *tR = out[1];
}

/* Simple Linear Hover PD baseline (sags under payload, drifts under wind, flips on big slaps) */
static void linear_pd_policy(const float s[6], float tx, float tz, float *tL, float *tR) {
    float T = 9.81f + 3.2f * (tz - s[1]) - 2.4f * s[3];
    float phi_des = clampf(-0.22f * (tx - s[0]) + 0.16f * s[2], -0.45f, 0.45f);
    float tau = 0.9f * (phi_des - s[4]) - 0.18f * s[5];
    *tL = clampf(0.5f * T - 0.5f * tau / ARM_L, 0.0f, T_MAX);
    *tR = clampf(0.5f * T + 0.5f * tau / ARM_L, 0.0f, T_MAX);
}

static void quad_deriv(const float s[6], float tL, float tR, float wx, float wz, float taug, float ds[6]) {
    float mass = env_params[2], Ixx = 0.04f * mass, g = env_params[6];
    float T = tL + tR;
    float tau = ARM_L * (tR - tL);
    float sp, cp; fast_sincosf(s[4], &sp, &cp);
    ds[0] = s[2]; ds[1] = s[3];
    ds[2] = (-T * sp + wx - 0.18f * s[2]) / mass;
    ds[3] = ( T * cp - mass * g + wz - 0.18f * s[3]) / mass;
    ds[4] = s[5];
    ds[5] = (tau + taug - 0.02f * s[5]) / Ixx;
}

static void rk4_sub(float s[6], float tL, float tR, float wx, float wz, float taug, float dt) {
    float k1[6], k2[6], k3[6], k4[6], tmp[6];
    quad_deriv(s, tL, tR, wx, wz, taug, k1);
    for (int i = 0; i < 6; i++) tmp[i] = s[i] + 0.5f * dt * k1[i];
    quad_deriv(tmp, tL, tR, wx, wz, taug, k2);
    for (int i = 0; i < 6; i++) tmp[i] = s[i] + 0.5f * dt * k2[i];
    quad_deriv(tmp, tL, tR, wx, wz, taug, k3);
    for (int i = 0; i < 6; i++) tmp[i] = s[i] + dt * k3[i];
    quad_deriv(tmp, tL, tR, wx, wz, taug, k4);
    for (int i = 0; i < 6; i++) s[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
    /* Soft arena floor / walls */
    if (s[1] < 0.12f) { s[1] = 0.12f; if (s[3] < 0.0f) s[3] *= -0.25f; s[2] *= 0.85f; }
    if (s[1] > 3.6f)  { s[1] = 3.6f;  if (s[3] > 0.0f) s[3] *= -0.25f; }
    if (s[0] < -3.4f) { s[0] = -3.4f; if (s[2] < 0.0f) s[2] *= -0.25f; }
    if (s[0] > 3.4f)  { s[0] = 3.4f;  if (s[2] > 0.0f) s[2] *= -0.25f; }
}

WASM_EXPORT void set_state(float x, float z, float vx, float vz, float phi, float om) {
    sim_state[0] = x; sim_state[1] = z; sim_state[2] = vx; sim_state[3] = vz;
    sim_state[4] = phi; sim_state[5] = om; sim_state[6] = 0; sim_state[7] = 0;
}

WASM_EXPORT void apply_disturbance(float dvx, float dvz, float dphi, float dom) {
    sim_state[2] += dvx; sim_state[3] += dvz; sim_state[4] += dphi; sim_state[5] += dom;
}

/* Step simulation: mode 0=Adel 1.58b, 1=Linear PD, 2=Motors Off */
WASM_EXPORT void step_sim(int32_t mode, float dt) {
    sim_time += dt;
    float s1, c1, s2, c2, s3, c3;
    fast_sincosf(1.9f * sim_time, &s1, &c1);
    fast_sincosf(3.7f * sim_time, &s2, &c2);
    fast_sincosf(2.6f * sim_time + 1.0f, &s3, &c3);
    float ta = env_params[4];
    float wx = env_params[3] + ta * (2.2f * s1 + 1.4f * c2);
    float wz = ta * (1.8f * s3);
    float taug = ta * (0.12f * c1);

    float tL = 0.0f, tR = 0.0f;
    if (mode == 0)      adel_quad_policy(sim_state, env_params[0], env_params[1], &tL, &tR);
    else if (mode == 1) linear_pd_policy(sim_state, env_params[0], env_params[1], &tL, &tR);

    float dmgL = env_params[5];
    rk4_sub(sim_state, tL * dmgL, tR, wx, wz, taug, 0.5f * dt);
    rk4_sub(sim_state, tL * dmgL, tR, wx, wz, taug, 0.5f * dt);
    sim_state[6] = tL * dmgL;
    sim_state[7] = tR;
    sim_state[8] = wx;
    sim_state[9] = wz;
}

WASM_EXPORT float bench_policy(int32_t iters) {
    float acc = 0.0f, tL = 0.0f, tR = 0.0f;
    for (int32_t i = 0; i < iters; i++) {
        adel_quad_policy(sim_state, env_params[0], env_params[1], &tL, &tR);
        acc += tL + tR;
    }
    return acc;
}
