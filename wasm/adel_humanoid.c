/*
 * Adel-3D-Runner (3D Remote-Controllable Running Humanoid): Freestanding C99 -> WASM (wasm32)
 * ===========================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~6 KB compiled .wasm!).
 *
 * Loads 582-byte ADH3 1.58-bit base-3 packed ternary + SO(5)^5 neural locomotion controller
 * and runs exact 3D floating-base bipedal SLIP + torso pitch/roll/yaw + 2-bone analytical
 * 3D knee IK (exporting all 15 3D skeleton joints directly from WASM linear memory!).
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define D_IN        10
#define H1          15
#define H2          10
#define D_OUT       5
#define N_TRITS     650
#define N_PACKED    130
#define N_FLOATS    110
#define MODEL_BYTES (12 + N_PACKED + N_FLOATS * 4) /* 582 bytes! */

#define OFF_WU1 0
#define OFF_WV1 150
#define OFF_WU2 300
#define OFF_WV2 450
#define OFF_WO  600

#define MASS     70.0f
#define I_PITCH  5.8f
#define I_ROLL   4.6f
#define GRAV     9.81f
#define L_LEG0   0.94f
#define HIP_HALF 0.13f
#define K_LEG    15500.0f
#define C_LEG    620.0f

static uint8_t model_buf[1024];
static int8_t  trits[N_TRITS];
static float   scales[5];
static float   bu1[15], bv1[15], V1[30];
static float   bu2[10], bv2[10], V2[20];
static float   bo[5];
static int32_t model_ready = 0;

/* Floating-base 3D Humanoid State */
static float hx, hy, hz;
static float hvx, hvy, hvz;
static float hyaw, hpitch, hroll, hdpitch, hdroll;
static float hphase;
static float fx[2], fy[2], fz[2];
static int32_t in_contact[2];

/* Live remote-control commands: [vf_cmd, vl_cmd, yaw_rate_cmd] */
static float cmd_buf[3] = { 0.0f, 0.0f, 0.0f };
/* Live environment: [wind_x, wind_y, quake_amp] */
static float env_buf[3] = { 0.0f, 0.0f, 0.0f };
static float sim_time = 0.0f;

/* Telemetry buffer:
   [0]x [1]y [2]z [3]vx [4]vy [5]vz [6]yaw [7]pitch [8]roll
   [9]speed [10]contact_L [11]contact_R [12]fallen [13]gnd_dx [14]gnd_dy [15]airborne */
static float telemetry[16];

/* 15 3D Skeleton Joints (x, y, z world coordinates for 3D Canvas renderer!):
   0:pelvis, 1:chest, 2:head,
   3:L_hip, 4:L_knee, 5:L_foot,
   6:R_hip, 7:R_knee, 8:R_foot,
   9:L_sh, 10:L_elbow, 11:L_hand,
   12:R_sh, 13:R_elbow, 14:R_hand */
static float joints3d[15 * 3];

/* Live neural activations */
static float act_z1_bilin[15];
static float act_z1_weyl[15];
static float act_z2_weyl[10];
static float act_out[5];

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

static float fast_sqrtf(float x) { return x <= 0.0f ? 0.0f : __builtin_sqrtf(x); }
static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static float fabsf_c(float x) { return x < 0.0f ? -x : x; }
static float wrap_2pi(float x) {
    const float tp = 6.283185307f;
    while (x >= tp) x -= tp;
    while (x < 0.0f) x += tp;
    return x;
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v; v.u = read_u32_le(p); return v.f;
}

/* Pointer exports */
WASM_EXPORT uint8_t* get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float*   get_telemetry_ptr(void) { return telemetry; }
WASM_EXPORT float*   get_joints_ptr(void)    { return joints3d; }
WASM_EXPORT float*   get_cmd_ptr(void)       { return cmd_buf; }
WASM_EXPORT float*   get_env_ptr(void)       { return env_buf; }
WASM_EXPORT float*   get_z1_bilin_ptr(void)  { return act_z1_bilin; }
WASM_EXPORT float*   get_z1_weyl_ptr(void)   { return act_z1_weyl; }
WASM_EXPORT float*   get_z2_weyl_ptr(void)   { return act_z2_weyl; }
WASM_EXPORT float*   get_act_out_ptr(void)   { return act_out; }

WASM_EXPORT int32_t init_model(int32_t len) {
    if (len < MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' ||
        model_buf[2] != 'H' || model_buf[3] != '3') return -2;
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
    for (int i = 0; i < 5;  i++) bo[i]     = read_f32_le(fp + 4 * (k++));
    model_ready = 1;
    return 0;
}

static void adel_3d_policy(float vf_cmd, float vl_cmd, float out[D_OUT]) {
    if (!model_ready) { for (int i = 0; i < 5; i++) out[i] = 0.0f; return; }
    float sy, cy; fast_sincosf(hyaw, &sy, &cy);
    float vf =  cy * hvx + sy * hvy;
    float vl = -sy * hvx + cy * hvy;

    float inp[D_IN] = {
        clampf((vf_cmd - vf) * 0.35f, -2.0f, 2.0f),
        clampf((vl_cmd - vl) * 0.45f, -2.0f, 2.0f),
        clampf(vf * 0.25f, -2.0f, 2.0f),
        clampf(vl * 0.40f, -2.0f, 2.0f),
        clampf((hz - 0.90f) * 3.0f, -2.0f, 2.0f),
        clampf(hvz * 0.40f, -2.0f, 2.0f),
        clampf(hpitch * 2.0f, -2.5f, 2.5f),
        clampf(hdpitch * 0.30f, -2.5f, 2.5f),
        clampf(hroll * 2.0f, -2.5f, 2.5f),
        clampf(hdroll * 0.30f, -2.5f, 2.5f)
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
    for (int o = 0; o < D_OUT; o++) {
        float acc = 0.0f;
        for (int i = 0; i < H2; i++) {
            int8_t qo = Wo[i * D_OUT + o];
            if (qo > 0) acc += act_z2_weyl[i]; else if (qo < 0) acc -= act_z2_weyl[i];
        }
        out[o] = fast_tanhf(acc * scales[4] + bo[o]);
        act_out[o] = out[o];
    }
}

/* Naive Fixed-Step PD baseline (no capture-point adaptation -> stumbles & falls on sprint/tackles!) */
static void naive_pd_policy(float vf_cmd, float vl_cmd, float out[D_OUT]) {
    out[0] = clampf(0.06f * vf_cmd, -0.3f, 0.3f);
    out[1] = clampf(0.06f * vl_cmd, -0.2f, 0.2f);
    out[2] = 0.0f;
    out[3] = clampf(-1.2f * hpitch - 0.15f * hdpitch, -1.0f, 1.0f);
    out[4] = clampf(-1.2f * hroll  - 0.15f * hdroll,  -1.0f, 1.0f);
    for (int i = 0; i < 5; i++) act_out[i] = out[i];
}

/* Helper to set joint j */
static void set_j(int j, float x, float y, float z) {
    joints3d[j * 3 + 0] = x; joints3d[j * 3 + 1] = y; joints3d[j * 3 + 2] = z;
}

/* Exact 2-bone analytical 3D knee IK: solves knee point bending forward along heading (fwd_x, fwd_y) */
static void solve_2bone_ik(
    float hx_, float hy_, float hz_,
    float fx_, float fy_, float fz_,
    float fwdx, float fwdy, float L_seg,
    float *kx, float *ky, float *kz
) {
    float dx = fx_ - hx_, dy = fy_ - hy_, dz = fz_ - hz_;
    float dist = fast_sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
    float max_d = 1.98f * L_seg;
    if (dist > max_d) dist = max_d;
    float midx = 0.5f * (hx_ + fx_), midy = 0.5f * (hy_ + fy_), midz = 0.5f * (hz_ + fz_);
    float h_bend = fast_sqrtf(L_seg * L_seg - 0.25f * dist * dist);
    /* Project heading forward direction orthogonal to hip->foot axis so knee bends cleanly forward! */
    float inv_d = 1.0f / (dist + 1e-6f);
    float ux = dx * inv_d, uy = dy * inv_d, uz = dz * inv_d;
    float dot = fwdx * ux + fwdy * uy;
    float bx = fwdx - dot * ux, by = fwdy - dot * uy, bz = -dot * uz;
    float bl = fast_sqrtf(bx * bx + by * by + bz * bz + 1e-6f);
    *kx = midx + (bx / bl) * h_bend;
    *ky = midy + (by / bl) * h_bend;
    *kz = midz + (bz / bl) * h_bend;
}

/* Reconstruct all 15 3D articulated humanoid skeleton joints from floating-base state */
static void compute_skeleton(void) {
    float sy, cy, sp, cp, sr, cr;
    fast_sincosf(hyaw, &sy, &cy);
    fast_sincosf(hpitch, &sp, &cp);
    fast_sincosf(hroll, &sr, &cr);

    /* Body axes in world coords (Forward F, Left L, Up U) */
    /* Rotate local (lx, ly, lz) by Roll(x) -> Pitch(y) -> Yaw(z) */
    #define TO_WORLD(lx, ly, lz, ox, oy, oz) do { \
        float y1 = cr*(ly) - sr*(lz), z1 = sr*(ly) + cr*(lz); \
        float x2 = cp*(lx) + sp*z1,   z2 = -sp*(lx) + cp*z1; \
        (ox) = hx + cy*x2 - sy*y1; (oy) = hy + sy*x2 + cy*y1; (oz) = hz + z2; \
    } while (0)

    set_j(0, hx, hy, hz); /* Pelvis */

    float cx, cyw, cz, headx, heady, headz;
    TO_WORLD(0.0f, 0.0f, 0.52f, cx, cyw, cz);
    TO_WORLD(0.0f, 0.0f, 0.72f, headx, heady, headz);
    set_j(1, cx, cyw, cz);
    set_j(2, headx, heady, headz);

    /* Left & Right Hips + Exact 2-Bone Analytical Knee IK */
    float lhx, lhy, lhz, rhx, rhy, rhz;
    TO_WORLD(0.0f,  HIP_HALF, -0.02f, lhx, lhy, lhz);
    TO_WORLD(0.0f, -HIP_HALF, -0.02f, rhx, rhy, rhz);
    set_j(3, lhx, lhy, lhz);
    set_j(6, rhx, rhy, rhz);
    set_j(5, fx[0], fy[0], fz[0]);
    set_j(8, fx[1], fy[1], fz[1]);

    float lkx, lky, lkz, rkx, rky, rkz;
    solve_2bone_ik(lhx, lhy, lhz, fx[0], fy[0], fz[0], cy, sy, 0.485f, &lkx, &lky, &lkz);
    solve_2bone_ik(rhx, rhy, rhz, fx[1], fy[1], fz[1], cy, sy, 0.485f, &rkx, &rky, &rkz);
    set_j(4, lkx, lky, lkz);
    set_j(7, rkx, rky, rkz);

    /* Shoulders + Athletic Counter-Phase Running Arms! */
    float lsx, lsy, lsz, rsx, rsy, rsz;
    TO_WORLD(0.0f,  0.22f, 0.48f, lsx, lsy, lsz);
    TO_WORLD(0.0f, -0.22f, 0.48f, rsx, rsy, rsz);
    set_j(9, lsx, lsy, lsz);
    set_j(12, rsx, rsy, rsz);

    float spd = fast_sqrtf(hvx * hvx + hvy * hvy);
    float s_ph, c_ph;
    fast_sincosf(hphase, &s_ph, &c_ph);
    float arm_amp = clampf(0.15f + 0.24f * spd, 0.0f, 0.92f);
    float swing_L = -arm_amp * s_ph; /* opposite to Left leg! */
    float swing_R =  arm_amp * s_ph;
    float bend = clampf(0.35f + 0.35f * spd, 0.35f, 1.35f); /* elbows bend cleanly when running! */

    float sL, cL, sR, cR, sLe, cLe, sRe, cRe;
    fast_sincosf(swing_L, &sL, &cL);
    fast_sincosf(swing_R, &sR, &cR);
    fast_sincosf(swing_L + bend, &sLe, &cLe);
    fast_sincosf(swing_R + bend, &sRe, &cRe);

    float lex, ley, lez, lhx2, lhy2, lhz2;
    TO_WORLD(0.30f * sL,  0.25f, 0.48f - 0.30f * cL, lex, ley, lez);
    TO_WORLD(0.30f * sL + 0.27f * sLe,  0.23f, 0.48f - 0.30f * cL - 0.27f * cLe, lhx2, lhy2, lhz2);
    set_j(10, lex, ley, lez);
    set_j(11, lhx2, lhy2, lhz2);

    float rex, rey, rez, rhx2, rhy2, rhz2;
    TO_WORLD(0.30f * sR, -0.25f, 0.48f - 0.30f * cR, rex, rey, rez);
    TO_WORLD(0.30f * sR + 0.27f * sRe, -0.23f, 0.48f - 0.30f * cR - 0.27f * cRe, rhx2, rhy2, rhz2);
    set_j(13, rex, rey, rez);
    set_j(14, rhx2, rhy2, rhz2);
    #undef TO_WORLD
}

WASM_EXPORT void reset_sim(void) {
    hx = 0.0f; hy = 0.0f; hz = 0.90f;
    hvx = 0.0f; hvy = 0.0f; hvz = 0.0f;
    hyaw = 0.0f; hpitch = 0.0f; hroll = 0.0f; hdpitch = 0.0f; hdroll = 0.0f;
    hphase = 0.0f;
    fx[0] = 0.0f; fy[0] =  HIP_HALF; fz[0] = 0.0f;
    fx[1] = 0.0f; fy[1] = -HIP_HALF; fz[1] = 0.0f;
    in_contact[0] = 1; in_contact[1] = 1;
    compute_skeleton();
}

WASM_EXPORT void set_cmd(float vf, float vl, float yaw_rate) {
    cmd_buf[0] = vf; cmd_buf[1] = vl; cmd_buf[2] = yaw_rate;
}

WASM_EXPORT void apply_tackle(float dvx_loc, float dvy_loc, float dpitch, float droll) {
    float sy, cy; fast_sincosf(hyaw, &sy, &cy);
    hvx += cy * dvx_loc - sy * dvy_loc;
    hvy += sy * dvx_loc + cy * dvy_loc;
    hdpitch += dpitch;
    hdroll  += droll;
}

/* mode: 0=Adel 1.58b Neural (582 B), 1=Naive Static PD, 2=Power Off */
WASM_EXPORT void step_sim(int32_t mode, float dt) {
    sim_time += dt;
    float vf_cmd = cmd_buf[0], vl_cmd = cmd_buf[1], yr_cmd = cmd_buf[2];

    float sq1, cq1, sq2, cq2;
    fast_sincosf(4.8f * sim_time, &sq1, &cq1);
    fast_sincosf(6.1f * sim_time, &sq2, &cq2);
    float qa = env_buf[2];
    float agx = qa * 1.8f * sq1;
    float agy = qa * 1.8f * cq2;
    float wx = env_buf[0], wy = env_buf[1];

    float act[D_OUT];
    if (mode == 0)      adel_3d_policy(vf_cmd, vl_cmd, act);
    else if (mode == 1) naive_pd_policy(vf_cmd, vl_cmd, act);
    else                for (int i = 0; i < 5; i++) { act[i] = 0.0f; act_out[i] = 0.0f; }

    int fallen = (hz < 0.48f || fabsf_c(hpitch) > 1.08f || fabsf_c(hroll) > 1.08f);
    if (fallen && mode == 2) {
        /* Stay collapsed until reset */
    }

    float sub_dt = 0.25f * dt;
    for (int sub = 0; sub < 4; sub++) {
        float foot_x_loc = 0.58f * act[0];
        float foot_y_loc = 0.36f * act[1];
        float push_ctrl  = act[2];
        float tau_p      = (mode == 2) ? 0.0f : (220.0f * act[3]);
        float tau_r      = (mode == 2) ? 0.0f : (220.0f * act[4]);

        if (!fallen) hyaw += yr_cmd * sub_dt;
        float sy, cy; fast_sincosf(hyaw, &sy, &cy);

        float spd = fast_sqrtf(hvx * hvx + hvy * hvy);
        float cspd = fast_sqrtf(vf_cmd * vf_cmd + vl_cmd * vl_cmd);
        float aspd = spd > cspd ? spd : cspd;
        int moving = (!fallen) && (aspd > 0.18f || fabsf_c(yr_cmd) > 0.15f || fabsf_c(hpitch) > 0.12f || fabsf_c(hroll) > 0.12f);
        float sfreq = moving ? clampf(2.0f + 0.42f * aspd, 2.0f, 3.6f) : 0.0f;

        float prev_ph = hphase;
        hphase = wrap_2pi(hphase + 6.2831853f * sfreq * sub_dt);
        float duty = moving ? clampf(0.62f - 0.06f * aspd, 0.38f, 0.62f) : 1.0f;

        for (int leg = 0; leg < 2; leg++) {
            float ph_l = (leg == 0) ? hphase : wrap_2pi(hphase + 3.14159265f);
            float p_pr = (leg == 0) ? prev_ph : wrap_2pi(prev_ph + 3.14159265f);
            float st_end = 6.2831853f * duty;
            int want_c = (!moving) ? 1 : (ph_l < st_end);
            if (mode == 2) want_c = 1;

            if (want_c && (!in_contact[leg] || (moving && p_pr > ph_l))) {
                float hl = (leg == 0) ? HIP_HALF : -HIP_HALF;
                fx[leg] = hx + cy * foot_x_loc - sy * (hl + foot_y_loc);
                fy[leg] = hy + sy * foot_x_loc + cy * (hl + foot_y_loc);
                fz[leg] = 0.0f;
            }
            in_contact[leg] = want_c;
            if (!want_c) {
                float u = clampf((ph_l - st_end) / (6.2831853f - st_end + 1e-4f), 0.0f, 1.0f);
                float hl = (leg == 0) ? HIP_HALF : -HIP_HALF;
                float tx = hx + cy * foot_x_loc - sy * (hl + foot_y_loc);
                float ty = hy + sy * foot_x_loc + cy * (hl + foot_y_loc);
                float a = clampf(16.0f * sub_dt, 0.0f, 1.0f);
                fx[leg] += (tx - fx[leg]) * a;
                fy[leg] += (ty - fy[leg]) * a;
                float su, cu; fast_sincosf(3.14159265f * u, &su, &cu);
                fz[leg] = (0.14f + 0.055f * aspd) * su;
            } else {
                fz[leg] = 0.0f;
            }
        }

        float Fx = wx - MASS * agx - 3.5f * hvx;
        float Fy = wy - MASS * agy - 3.5f * hvy;
        float Fz = -MASS * GRAV;
        float Mp = tau_p - 18.0f * hdpitch;
        float Mr = tau_r - 16.0f * hdroll;

        float sp, cp, sr, cr;
        fast_sincosf(hpitch, &sp, &cp);
        fast_sincosf(hroll,  &sr, &cr);

        int n_st = in_contact[0] + in_contact[1];
        float k_sh = (n_st == 2) ? 0.55f : 1.0f;

        if (mode != 2) {
            for (int leg = 0; leg < 2; leg++) {
                if (!in_contact[leg]) continue;
                float hl = (leg == 0) ? HIP_HALF : -HIP_HALF;
                float rx = (hx - sy * hl) - fx[leg];
                float ry = (hy + cy * hl) - fy[leg];
                float rz = hz;
                float len = fast_sqrtf(rx * rx + ry * ry + rz * rz + 1e-5f);
                float comp = L_LEG0 - len;
                if (comp > -0.06f) {
                    float ux = rx / len, uy = ry / len, uz = rz / len;
                    float ldot = hvx * ux + hvy * uy + hvz * uz;
                    float f_mag = k_sh * (K_LEG * comp - C_LEG * ldot + 650.0f * (0.35f + push_ctrl));
                    if (f_mag < 0.0f) f_mag = 0.0f;
                    if (f_mag > 2600.0f) f_mag = 2600.0f;
                    float flx = f_mag * ux, fly = f_mag * uy, flz = f_mag * uz;
                    Fx += flx; Fy += fly; Fz += flz;

                    float r_fwd =  cy * rx + sy * ry, r_lat = -sy * rx + cy * ry;
                    float f_fwd =  cy * flx + sy * fly, f_lat = -sy * flx + cy * fly;
                    Mp += 0.22f * (flz * r_fwd - f_fwd * rz) + MASS * GRAV * 0.34f * sp;
                    Mr += 0.22f * (-flz * r_lat + f_lat * rz) + MASS * GRAV * 0.34f * sr;
                }
            }
        }
        if (n_st == 0 || mode == 2) {
            Mp += MASS * GRAV * 0.25f * sp;
            Mr += MASS * GRAV * 0.25f * sr;
        }

        float wf =  cy * (wx - MASS * agx) + sy * (wy - MASS * agy);
        float wl = -sy * (wx - MASS * agx) + cy * (wy - MASS * agy);
        Mp += 0.38f * wf;
        Mr -= 0.38f * wl;

        hvx += (Fx / MASS) * sub_dt; hvy += (Fy / MASS) * sub_dt; hvz += (Fz / MASS) * sub_dt;
        hx  += hvx * sub_dt; hy += hvy * sub_dt; hz += hvz * sub_dt;
        if (hz < 0.22f) { hz = 0.22f; if (hvz < 0.0f) hvz *= -0.15f; hvx *= 0.92f; hvy *= 0.92f; }

        hdpitch += (Mp / I_PITCH) * sub_dt;
        hdroll  += (Mr / I_ROLL)  * sub_dt;
        hpitch  = clampf(hpitch + hdpitch * sub_dt, -1.45f, 1.45f);
        hroll   = clampf(hroll  + hdroll  * sub_dt, -1.45f, 1.45f);
    }

    compute_skeleton();
    float spd_now = fast_sqrtf(hvx * hvx + hvy * hvy);
    telemetry[0] = hx; telemetry[1] = hy; telemetry[2] = hz;
    telemetry[3] = hvx; telemetry[4] = hvy; telemetry[5] = hvz;
    telemetry[6] = hyaw; telemetry[7] = hpitch; telemetry[8] = hroll;
    telemetry[9] = spd_now;
    telemetry[10] = (float)in_contact[0];
    telemetry[11] = (float)in_contact[1];
    telemetry[12] = (hz < 0.48f || fabsf_c(hpitch) > 1.05f || fabsf_c(hroll) > 1.05f) ? 1.0f : 0.0f;
    telemetry[13] = -qa * 0.08f * sq1;
    telemetry[14] = -qa * 0.05f * cq2;
    telemetry[15] = (in_contact[0] == 0 && in_contact[1] == 0) ? 1.0f : 0.0f;
}

WASM_EXPORT float bench_policy(int32_t iters) {
    float out[5], acc = 0.0f;
    for (int32_t i = 0; i < iters; i++) {
        adel_3d_policy(cmd_buf[0], cmd_buf[1], out);
        acc += out[0] + out[3];
    }
    return acc;
}
