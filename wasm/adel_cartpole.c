/*
 * Adel-Tiny-CartPole: Freestanding Pure-C99 -> WebAssembly (wasm32) Robotics Control Engine
 * =========================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~3.5 KB compiled .wasm!).
 *
 * Runs exact nonlinear RK4 Cart-Pole physics + 528-byte 1.58-bit Ternary Bilinear + SO(5)^5
 * neural controller (zero-multiplication ternary inner loops) + Classic Linear LQR baseline.
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define N_TRITS    460
#define N_PACKED   92
#define N_FLOATS   106
#define MODEL_BYTES (12 + N_PACKED + N_FLOATS * 4) /* 528 bytes! */

#define OFF_WU1  0
#define OFF_WV1  75
#define OFF_WU2  150
#define OFF_WV2  300
#define OFF_WO   450

#define F_MAX    18.0f
#define RAIL_LIM 2.4f

static uint8_t model_buf[1024];
static int8_t  trits[N_TRITS];

static float scales[5];
static float bu1[15], bv1[15], V1[30];
static float bu2[10], bv2[10], V2[20];
static float bo_val;
static int32_t model_ready = 0;

/* Live simulation state: [x, x_dot, theta, theta_dot, u_force, energy] */
static float sim_state[6];
/* Live physics parameters: [M, m, l, g, wind] */
static float phys_params[5] = { 1.0f, 0.2f, 0.5f, 9.81f, 0.0f };

/* Exposed neural activations for real-time browser visualization */
static float act_in[5];
static float act_z1_bilin[15];
static float act_z1_weyl[15];
static float act_z2_weyl[10];

/* Freestanding math (zero libm / zero JS imports) */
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

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v; v.u = read_u32_le(p); return v.f;
}

/* Pointer exports */
WASM_EXPORT uint8_t* get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float*   get_state_ptr(void)     { return sim_state; }
WASM_EXPORT float*   get_phys_ptr(void)      { return phys_params; }
WASM_EXPORT float*   get_act_in_ptr(void)    { return act_in; }
WASM_EXPORT float*   get_z1_bilin_ptr(void)  { return act_z1_bilin; }
WASM_EXPORT float*   get_z1_weyl_ptr(void)   { return act_z1_weyl; }
WASM_EXPORT float*   get_z2_weyl_ptr(void)   { return act_z2_weyl; }

/* Decode 528-byte ADC1 base-3 packed ternary controller */
WASM_EXPORT int32_t init_model(int32_t len) {
    if (len < MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' ||
        model_buf[2] != 'C' || model_buf[3] != '1') return -2;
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
    for (int32_t i = 0; i < 5;  i++) scales[i] = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 15; i++) bu1[i]    = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 15; i++) bv1[i]    = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 30; i++) V1[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 10; i++) bu2[i]    = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 10; i++) bv2[i]    = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 20; i++) V2[i]     = read_f32_le(fp + 4 * (k++));
    bo_val = read_f32_le(fp + 4 * (k++));
    model_ready = 1;
    return 0;
}

/* Zero-multiplication 1.58-bit Adel Cart-Pole forward pass */
WASM_EXPORT float adel_policy(float x, float xd, float th, float thd) {
    if (!model_ready) return 0.0f;
    float st, ct;
    fast_sincosf(th, &st, &ct);
    act_in[0] = st;
    act_in[1] = ct;
    act_in[2] = thd * 0.2f;
    act_in[3] = x * (1.0f / RAIL_LIM);
    act_in[4] = xd * 0.25f;

    /* Layer 1: Bilinear CP-Tensor (5 -> 15, 0-mult ternary) */
    const int8_t *Wu1 = trits + OFF_WU1;
    const int8_t *Wv1 = trits + OFF_WV1;
    for (int32_t j = 0; j < 15; j++) {
        float au = 0.0f, av = 0.0f;
        for (int32_t i = 0; i < 5; i++) {
            float v = act_in[i];
            int8_t qu = Wu1[i * 15 + j], qv = Wv1[i * 15 + j];
            if (qu > 0) au += v; else if (qu < 0) au -= v;
            if (qv > 0) av += v; else if (qv < 0) av -= v;
        }
        float z = fast_tanhf(au * scales[0] + bu1[j]) * fast_tanhf(av * scales[1] + bv1[j]);
        act_z1_bilin[j] = z;
        act_z1_weyl[j]  = z;
    }

    /* Layer 2: Odd-Block SO(5)^3 Householder reflections (exact isometry) */
    for (int32_t blk = 0; blk < 3; blk++) {
        float *zb = act_z1_weyl + blk * 5;
        for (int32_t k = 0; k < 2; k++) {
            const float *vk = V1 + (blk * 2 + k) * 5;
            float n2 = 1e-6f, dot = 0.0f;
            for (int32_t d = 0; d < 5; d++) { n2 += vk[d] * vk[d]; dot += zb[d] * vk[d]; }
            float c = 2.0f * dot / n2;
            for (int32_t d = 0; d < 5; d++) zb[d] -= c * vk[d];
        }
    }

    /* Layer 3: Bilinear CP-Tensor (15 -> 10, 0-mult ternary) */
    const int8_t *Wu2 = trits + OFF_WU2;
    const int8_t *Wv2 = trits + OFF_WV2;
    for (int32_t j = 0; j < 10; j++) {
        float au = 0.0f, av = 0.0f;
        for (int32_t i = 0; i < 15; i++) {
            float v = act_z1_weyl[i];
            int8_t qu = Wu2[i * 10 + j], qv = Wv2[i * 10 + j];
            if (qu > 0) au += v; else if (qu < 0) au -= v;
            if (qv > 0) av += v; else if (qv < 0) av -= v;
        }
        float u = au * scales[2] + bu2[j];
        if (u < 0.0f) u = 0.0f;
        float v = fast_tanhf(av * scales[3] + bv2[j]);
        act_z2_weyl[j] = u * v;
    }

    /* Layer 4: Odd-Block SO(5)^2 Householder reflections */
    for (int32_t blk = 0; blk < 2; blk++) {
        float *zb = act_z2_weyl + blk * 5;
        for (int32_t k = 0; k < 2; k++) {
            const float *vk = V2 + (blk * 2 + k) * 5;
            float n2 = 1e-6f, dot = 0.0f;
            for (int32_t d = 0; d < 5; d++) { n2 += vk[d] * vk[d]; dot += zb[d] * vk[d]; }
            float c = 2.0f * dot / n2;
            for (int32_t d = 0; d < 5; d++) zb[d] -= c * vk[d];
        }
    }

    /* Layer 5: Ternary Linear Readout (10 -> 1) */
    const int8_t *Wo = trits + OFF_WO;
    float acc = 0.0f;
    for (int32_t i = 0; i < 10; i++) {
        if (Wo[i] > 0) acc += act_z2_weyl[i];
        else if (Wo[i] < 0) acc -= act_z2_weyl[i];
    }
    return F_MAX * fast_tanhf(acc * scales[4] + bo_val);
}

/* Classic Linear LQR baseline (exact small-angle linearization around theta = 0;
   stabilizes small pokes < ~30 deg, fails on 180-deg swing-up and heavy shoves!) */
static float lqr_policy(float x, float xd, float th, float thd) {
    float st, ct;
    fast_sincosf(th, &st, &ct);
    /* Linearized LQR gains around upright equilibrium (theta ~ 0 => sin(theta) ~ theta) */
    float u = 2.0f * x + 3.2f * xd + 36.0f * st + 7.5f * thd;
    if (u > F_MAX) u = F_MAX;
    if (u < -F_MAX) u = -F_MAX;
    return u;
}

static void cartpole_deriv(const float s[4], float u, float ds[4]) {
    float M = phys_params[0], m = phys_params[1], l = phys_params[2];
    float g = phys_params[3], wind = phys_params[4];
    float xd = s[1], th = s[2], thd = s[3];
    float st, ct;
    fast_sincosf(th, &st, &ct);
    float f_net = u + wind - 0.05f * xd;
    float den = M + m * st * st;
    ds[0] = xd;
    ds[1] = (f_net + m * st * (l * thd * thd - g * ct)) / den;
    ds[2] = thd;
    ds[3] = (-f_net * ct - m * l * thd * thd * ct * st + (M + m) * g * st - 0.015f * thd / (m * l)) / (l * den);
}

static void rk4_substep(float s[4], float u, float dt) {
    float k1[4], k2[4], k3[4], k4[4], tmp[4];
    cartpole_deriv(s, u, k1);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + 0.5f * dt * k1[i];
    cartpole_deriv(tmp, u, k2);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + 0.5f * dt * k2[i];
    cartpole_deriv(tmp, u, k3);
    for (int i = 0; i < 4; i++) tmp[i] = s[i] + dt * k3[i];
    cartpole_deriv(tmp, u, k4);
    for (int i = 0; i < 4; i++) s[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
    if (s[0] > RAIL_LIM)  { s[0] = RAIL_LIM;  if (s[1] > 0.0f) s[1] *= -0.3f; }
    if (s[0] < -RAIL_LIM) { s[0] = -RAIL_LIM; if (s[1] < 0.0f) s[1] *= -0.3f; }
}

WASM_EXPORT void set_state(float x, float xd, float th, float thd) {
    sim_state[0] = x; sim_state[1] = xd; sim_state[2] = th; sim_state[3] = thd;
    sim_state[4] = 0.0f; sim_state[5] = 0.0f;
}

WASM_EXPORT void apply_impulse(float dx_dot, float dth_dot) {
    sim_state[1] += dx_dot;
    sim_state[3] += dth_dot;
}

/* Advance simulation by dt (2 RK4 substeps); mode: 0=Adel, 1=LQR, 2=Off */
WASM_EXPORT float step_sim(int32_t mode, float dt) {
    float u = 0.0f;
    if (mode == 0)      u = adel_policy(sim_state[0], sim_state[1], sim_state[2], sim_state[3]);
    else if (mode == 1) u = lqr_policy(sim_state[0], sim_state[1], sim_state[2], sim_state[3]);
    else                u = 0.0f;

    rk4_substep(sim_state, u, 0.5f * dt);
    rk4_substep(sim_state, u, 0.5f * dt);
    sim_state[4] = u;

    /* Compute pole mechanical energy (normalized: 0 = upright rest) */
    float m = phys_params[1], l = phys_params[2], g = phys_params[3];
    float st, ct;
    fast_sincosf(sim_state[2], &st, &ct);
    sim_state[5] = 0.5f * m * l * l * sim_state[3] * sim_state[3] + m * g * l * (ct - 1.0f);
    return u;
}

WASM_EXPORT float bench_policy(int32_t iters) {
    float acc = 0.0f;
    for (int32_t i = 0; i < iters; i++) {
        acc += adel_policy(sim_state[0], sim_state[1], sim_state[2], sim_state[3]);
    }
    return acc;
}
