/*
 * Adel-Tiny-Go (9x9 Go): Freestanding Pure-C99 -> WebAssembly (wasm32) Engine + PUCT MCTS
 * =======================================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~7 KB compiled .wasm!).
 *
 * Loads 5,386-byte (5.26 KB) ADG1 1.58-bit base-3 packed ternary neural network:
 *   - 6x9x9 board planes (own, opp, empty, 1-lib atari, 2-lib tension, last_move)
 *   - Stem Conv3x3 (6->24) + 4 Residual Conv3x3 Blocks (24->24), zero-mult H=1 ternary
 *   - Policy Head (24->8->1 + Pass GAP) [82 actions]
 *   - Adel Geometric Value Head (48 -> Bilinear CP-Tensor 10 -> SO(5)^2 Weyl -> tanh)
 *   - AlphaZero PUCT Monte-Carlo Tree Search (up to 1,024 nodes, zero malloc!)
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define N_SQ       81
#define N_ACT      82
#define C_IN       6
#define CH         24
#define P_CH       8
#define V_DIM      10

#define SZ_W0      (C_IN * 9 * CH)    /* 1,296 */
#define SZ_W1      (CH * 9 * CH)      /* 5,184 */
#define SZ_W2      (CH * 9 * CH)      /* 5,184 */
#define SZ_W3      (CH * 9 * CH)      /* 5,184 */
#define SZ_W4      (CH * 9 * CH)      /* 5,184 */
#define SZ_WP1     (CH * P_CH)        /* 192 */
#define SZ_WP2     (P_CH * 1)         /* 8 */
#define SZ_WPASS   (CH * 1)           /* 24 */
#define SZ_WVU     ((2 * CH) * V_DIM) /* 480 */
#define SZ_WVV     ((2 * CH) * V_DIM) /* 480 */
#define SZ_WVO     (V_DIM * 1)        /* 10 */

#define N_TRITS    23226
#define N_PACKED   4646
#define N_SCALES   11
#define N_FLOATS   182
#define MODEL_BYTES (12 + N_PACKED + N_FLOATS * 4) /* 5,386 bytes */

#define OFF_W0     0
#define OFF_W1     (OFF_W0 + SZ_W0)
#define OFF_W2     (OFF_W1 + SZ_W1)
#define OFF_W3     (OFF_W2 + SZ_W2)
#define OFF_W4     (OFF_W3 + SZ_W3)
#define OFF_WP1    (OFF_W4 + SZ_W4)
#define OFF_WP2    (OFF_WP1 + SZ_WP1)
#define OFF_WPASS  (OFF_WP2 + SZ_WP2)
#define OFF_WVU    (OFF_WPASS + SZ_WPASS)
#define OFF_WVV    (OFF_WVU + SZ_WVU)
#define OFF_WVO    (OFF_WVV + SZ_WVV)

#define MCTS_MAX_NODES 1024

/* Static model buffers */
static uint8_t model_buf[8192];
static int8_t  trits[N_TRITS];
static float   scales[N_SCALES];
static float   b0[CH], b1[CH], b2[CH], b3[CH], b4[CH];
static float   bp1[P_CH], bp2_val, bpass_val;
static float   bvu[V_DIM], bvv[V_DIM], V_weyl[20], bvo_val;
static int32_t model_ready = 0;

/* Live board & telemetry exports */
typedef struct {
    uint8_t  b[N_SQ];
    int8_t   to_play;
    int8_t   ko_sq;
    int8_t   last_move;
    uint8_t  passes;
    uint16_t ply;
    uint16_t cap_b, cap_w;
} GoBoard;

static GoBoard g_board;
static float   g_komi = 5.5f;
static int32_t g_meta[8]; /* [to_play, ko_sq, last_move, passes, ply, cap_b, cap_w, game_over] */
static int32_t g_mcts_visits[N_ACT];
static float   g_policy_probs[N_ACT];
static float   g_v_bilin[V_DIM];
static float   g_v_weyl[V_DIM];
static float   g_black_winrate = 0.5f;

/* MCTS static node pool (zero malloc!) */
typedef struct {
    int32_t visits;
    int16_t child[N_ACT];
    int16_t N[N_ACT];
    float   W[N_ACT];
    float   P[N_ACT];
    uint8_t legal[N_ACT];
    uint8_t expanded;
} MCTSNode;

static MCTSNode g_pool[MCTS_MAX_NODES];
static int32_t  g_n_nodes = 0;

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

static float fast_sqrtf(float x) { return x <= 0.0f ? 0.0f : __builtin_sqrtf(x); }

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v; v.u = read_u32_le(p); return v.f;
}

/* Pointer exports */
WASM_EXPORT uint8_t* get_model_buf_ptr(void)   { return model_buf; }
WASM_EXPORT uint8_t* get_board_ptr(void)       { return g_board.b; }
WASM_EXPORT int32_t* get_meta_ptr(void)        { return g_meta; }
WASM_EXPORT int32_t* get_mcts_visits_ptr(void) { return g_mcts_visits; }
WASM_EXPORT float*   get_policy_ptr(void)      { return g_policy_probs; }
WASM_EXPORT float*   get_v_bilin_ptr(void)     { return g_v_bilin; }
WASM_EXPORT float*   get_v_weyl_ptr(void)      { return g_v_weyl; }
WASM_EXPORT float    get_winrate(void)         { return g_black_winrate; }

/* Exact 9x9 Go Rules */
static int go_group_info(const uint8_t b[N_SQ], int start, uint8_t stones[N_SQ], int *n_stones, int *one_lib) {
    uint8_t col = b[start];
    uint8_t vis[N_SQ], lib_vis[N_SQ];
    for (int i = 0; i < N_SQ; i++) { vis[i] = 0; lib_vis[i] = 0; }
    int q[N_SQ], qh = 0, qt = 0, libs = 0, ns = 0;
    q[qt++] = start; vis[start] = 1;
    while (qh < qt) {
        int u = q[qh++];
        if (stones) stones[ns] = (uint8_t)u;
        ns++;
        int r = u / 9, c = u % 9;
        int nbs[4] = { r > 0 ? u - 9 : -1, r < 8 ? u + 9 : -1, c > 0 ? u - 1 : -1, c < 8 ? u + 1 : -1 };
        for (int i = 0; i < 4; i++) {
            int nb = nbs[i];
            if (nb < 0) continue;
            if (b[nb] == 0) {
                if (!lib_vis[nb]) { lib_vis[nb] = 1; libs++; if (one_lib) *one_lib = nb; }
            } else if (b[nb] == col && !vis[nb]) {
                vis[nb] = 1; q[qt++] = nb;
            }
        }
    }
    if (n_stones) *n_stones = ns;
    return libs;
}

static int go_play_internal(GoBoard *g, int mv) {
    int me = g->to_play, opp = 3 - me;
    if (mv == 81) {
        g->passes++;
        g->ko_sq = -1;
        g->last_move = 81;
        g->to_play = (int8_t)opp;
        g->ply++;
        return 1;
    }
    if (mv < 0 || mv >= N_SQ || g->b[mv] != 0 || mv == g->ko_sq) return 0;

    uint8_t saved[N_SQ];
    for (int i = 0; i < N_SQ; i++) saved[i] = g->b[i];
    g->b[mv] = (uint8_t)me;

    int r = mv / 9, c = mv % 9;
    int nbs[4] = { r > 0 ? mv - 9 : -1, r < 8 ? mv + 9 : -1, c > 0 ? mv - 1 : -1, c < 8 ? mv + 1 : -1 };
    int total_cap = 0, cap_single = -1;
    uint8_t grp[N_SQ];

    for (int i = 0; i < 4; i++) {
        int nb = nbs[i];
        if (nb >= 0 && g->b[nb] == opp) {
            int ns = 0;
            if (go_group_info(g->b, nb, grp, &ns, 0) == 0) {
                for (int k = 0; k < ns; k++) g->b[grp[k]] = 0;
                total_cap += ns;
                if (ns == 1) cap_single = grp[0];
            }
        }
    }

    int my_ns = 0, my_lib = -1;
    int my_libs = go_group_info(g->b, mv, 0, &my_ns, &my_lib);
    if (my_libs == 0) {
        for (int i = 0; i < N_SQ; i++) g->b[i] = saved[i];
        return 0;
    }
    if (total_cap == 1 && my_ns == 1 && my_libs == 1 && my_lib == cap_single) g->ko_sq = (int8_t)cap_single;
    else g->ko_sq = -1;

    if (me == 1) g->cap_b += (uint16_t)total_cap;
    else         g->cap_w += (uint16_t)total_cap;
    g->passes = 0;
    g->last_move = (int8_t)mv;
    g->to_play = (int8_t)opp;
    g->ply++;
    return 1;
}

static int go_is_legal_internal(const GoBoard *g, int mv) {
    if (mv == 81) return 1;
    if (mv < 0 || mv >= N_SQ || g->b[mv] != 0 || mv == g->ko_sq) return 0;
    GoBoard tmp = *g;
    return go_play_internal(&tmp, mv);
}

static int go_is_true_eye(const GoBoard *g, int mv, int col) {
    int r = mv / 9, c = mv % 9;
    int nbs[4] = { r > 0 ? mv - 9 : -1, r < 8 ? mv + 9 : -1, c > 0 ? mv - 1 : -1, c < 8 ? mv + 1 : -1 };
    for (int i = 0; i < 4; i++) if (nbs[i] >= 0 && g->b[nbs[i]] != col) return 0;
    int opp = 3 - col, opp_diag = 0, on_edge = (r == 0 || r == 8 || c == 0 || c == 8);
    int dr[4] = { -1, -1, 1, 1 }, dc[4] = { -1, 1, -1, 1 };
    for (int i = 0; i < 4; i++) {
        int rr = r + dr[i], cc = c + dc[i];
        if (rr >= 0 && rr < 9 && cc >= 0 && cc < 9 && g->b[rr * 9 + cc] == opp) opp_diag++;
    }
    return on_edge ? (opp_diag == 0) : (opp_diag <= 1);
}

static float go_score_internal(const GoBoard *g, float komi) {
    int b_area = 0, w_area = 0;
    uint8_t vis[N_SQ];
    for (int i = 0; i < N_SQ; i++) vis[i] = 0;
    int q[N_SQ];
    for (int i = 0; i < N_SQ; i++) {
        if (g->b[i] == 1) { b_area++; continue; }
        if (g->b[i] == 2) { w_area++; continue; }
        if (vis[i]) continue;
        int qh = 0, qt = 0, tb = 0, tw = 0;
        q[qt++] = i; vis[i] = 1;
        while (qh < qt) {
            int u = q[qh++];
            int r = u / 9, c = u % 9;
            int nbs[4] = { r > 0 ? u - 9 : -1, r < 8 ? u + 9 : -1, c > 0 ? u - 1 : -1, c < 8 ? u + 1 : -1 };
            for (int k = 0; k < 4; k++) {
                int nb = nbs[k];
                if (nb < 0) continue;
                if (g->b[nb] == 1) tb = 1;
                else if (g->b[nb] == 2) tw = 1;
                else if (!vis[nb]) { vis[nb] = 1; q[qt++] = nb; }
            }
        }
        if (tb && !tw) b_area += qt;
        else if (tw && !tb) w_area += qt;
    }
    return (float)(b_area - w_area) - komi;
}

static void sync_meta(void) {
    g_meta[0] = g_board.to_play;
    g_meta[1] = g_board.ko_sq;
    g_meta[2] = g_board.last_move;
    g_meta[3] = g_board.passes;
    g_meta[4] = g_board.ply;
    g_meta[5] = g_board.cap_b;
    g_meta[6] = g_board.cap_w;
    g_meta[7] = (g_board.passes >= 2 || g_board.ply >= 160) ? 1 : 0;
}

WASM_EXPORT void new_game(float komi) {
    for (int i = 0; i < N_SQ; i++) g_board.b[i] = 0;
    g_board.to_play = 1;
    g_board.ko_sq = -1;
    g_board.last_move = -1;
    g_board.passes = 0;
    g_board.ply = 0;
    g_board.cap_b = 0;
    g_board.cap_w = 0;
    g_komi = komi;
    g_black_winrate = 0.5f;
    for (int a = 0; a < N_ACT; a++) { g_mcts_visits[a] = 0; g_policy_probs[a] = 0.0f; }
    sync_meta();
}

WASM_EXPORT int32_t is_legal_move(int32_t mv) { return go_is_legal_internal(&g_board, mv); }

WASM_EXPORT int32_t play_move(int32_t mv) {
    int ok = go_play_internal(&g_board, mv);
    sync_meta();
    return ok;
}

WASM_EXPORT float get_score(void) { return go_score_internal(&g_board, g_komi); }

/* Decode 5,386-byte ADG1 base-3 packed model */
WASM_EXPORT int32_t init_model(int32_t len) {
    if (len < MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' ||
        model_buf[2] != 'G' || model_buf[3] != '1') return -2;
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
    for (int i = 0; i < N_SCALES; i++) scales[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < CH; i++) b0[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < CH; i++) b1[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < CH; i++) b2[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < CH; i++) b3[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < CH; i++) b4[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < P_CH; i++) bp1[i] = read_f32_le(fp + 4 * (k++));
    bp2_val   = read_f32_le(fp + 4 * (k++));
    bpass_val = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < V_DIM; i++) bvu[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < V_DIM; i++) bvv[i] = read_f32_le(fp + 4 * (k++));
    for (int i = 0; i < 20; i++)    V_weyl[i] = read_f32_le(fp + 4 * (k++));
    bvo_val = read_f32_le(fp + 4 * (k++));

    model_ready = 1;
    new_game(5.5f);
    return 0;
}

/* Zero-multiplication 1.58-bit ternary 3x3 convolution (pad=1) on 9x9 board */
static void conv3x3_ternary_fwd(
    const float *in, int Cin, const int8_t *W, float sc, const float *b, int Cout,
    const float *res_in, float *out
) {
    for (int oc = 0; oc < Cout; oc++) {
        float acc_ch[N_SQ];
        for (int i = 0; i < N_SQ; i++) acc_ch[i] = 0.0f;

        for (int ic = 0; ic < Cin; ic++) {
            const float *ich = in + ic * N_SQ;
            const int8_t *wk = W + (oc * Cin + ic) * 9;
            for (int dr = -1; dr <= 1; dr++) {
                for (int dc = -1; dc <= 1; dc++) {
                    int8_t q = wk[(dr + 1) * 3 + (dc + 1)];
                    if (q == 0) continue; /* exact zero skip! */
                    int r0 = dr < 0 ? 1 : 0, r1 = dr > 0 ? 8 : 9;
                    int c0 = dc < 0 ? 1 : 0, c1 = dc > 0 ? 8 : 9;
                    if (q > 0) {
                        for (int r = r0; r < r1; r++)
                            for (int c = c0; c < c1; c++)
                                acc_ch[r * 9 + c] += ich[(r + dr) * 9 + (c + dc)];
                    } else {
                        for (int r = r0; r < r1; r++)
                            for (int c = c0; c < c1; c++)
                                acc_ch[r * 9 + c] -= ich[(r + dr) * 9 + (c + dc)];
                    }
                }
            }
        }
        float bias = b[oc];
        float *och = out + oc * N_SQ;
        const float *rch = res_in ? (res_in + oc * N_SQ) : 0;
        for (int i = 0; i < N_SQ; i++) {
            float v = acc_ch[i] * sc + bias + (rch ? rch[i] : 0.0f);
            och[i] = v > 0.0f ? v : 0.0f;
        }
    }
}

static void net_eval_board(const GoBoard *g, float logits[N_ACT], float *val_out, int save_vis) {
    float feat[C_IN * N_SQ];
    for (int i = 0; i < C_IN * N_SQ; i++) feat[i] = 0.0f;
    int me = g->to_play, opp = 3 - me;
    uint8_t done[N_SQ], grp[N_SQ];
    for (int i = 0; i < N_SQ; i++) done[i] = 0;

    for (int i = 0; i < N_SQ; i++) {
        uint8_t s = g->b[i];
        if (s == me)       feat[0 * N_SQ + i] = 1.0f;
        else if (s == opp) feat[1 * N_SQ + i] = 1.0f;
        else               feat[2 * N_SQ + i] = 1.0f;
        if (s != 0 && !done[i]) {
            int ns = 0;
            int libs = go_group_info(g->b, i, grp, &ns, 0);
            for (int k = 0; k < ns; k++) {
                int sq = grp[k]; done[sq] = 1;
                if (libs == 1) feat[3 * N_SQ + sq] = 1.0f;
                else if (libs == 2) feat[4 * N_SQ + sq] = 1.0f;
            }
        }
    }
    if (g->last_move >= 0 && g->last_move < N_SQ) feat[5 * N_SQ + g->last_move] = 1.0f;

    float h0[CH * N_SQ], h1[CH * N_SQ], h2[CH * N_SQ], h3[CH * N_SQ], h4[CH * N_SQ];
    conv3x3_ternary_fwd(feat, C_IN, trits + OFF_W0, scales[0], b0, CH, 0,  h0);
    conv3x3_ternary_fwd(h0,   CH,   trits + OFF_W1, scales[1], b1, CH, h0, h1);
    conv3x3_ternary_fwd(h1,   CH,   trits + OFF_W2, scales[2], b2, CH, h1, h2);
    conv3x3_ternary_fwd(h2,   CH,   trits + OFF_W3, scales[3], b3, CH, h2, h3);
    conv3x3_ternary_fwd(h3,   CH,   trits + OFF_W4, scales[4], b4, CH, h3, h4);

    /* Policy Head (0-mult ternary) */
    float p1[P_CH * N_SQ];
    const int8_t *Wp1 = trits + OFF_WP1;
    const int8_t *Wp2 = trits + OFF_WP2;
    for (int oc = 0; oc < P_CH; oc++) {
        for (int sq = 0; sq < N_SQ; sq++) {
            float acc = 0.0f;
            for (int ic = 0; ic < CH; ic++) {
                int8_t q = Wp1[oc * CH + ic];
                if (q > 0) acc += h4[ic * N_SQ + sq];
                else if (q < 0) acc -= h4[ic * N_SQ + sq];
            }
            float v = acc * scales[5] + bp1[oc];
            p1[oc * N_SQ + sq] = v > 0.0f ? v : 0.0f;
        }
    }
    for (int sq = 0; sq < N_SQ; sq++) {
        float acc = 0.0f;
        for (int ic = 0; ic < P_CH; ic++) {
            if (Wp2[ic] > 0) acc += p1[ic * N_SQ + sq];
            else if (Wp2[ic] < 0) acc -= p1[ic * N_SQ + sq];
        }
        logits[sq] = acc * scales[6] + bp2_val;
    }

    float pool[2 * CH];
    for (int c = 0; c < CH; c++) {
        const float *chp = h4 + c * N_SQ;
        float s = 0.0f, mv = -1e30f;
        for (int sq = 0; sq < N_SQ; sq++) { s += chp[sq]; if (chp[sq] > mv) mv = chp[sq]; }
        pool[c] = s * (1.0f / (float)N_SQ);
        pool[CH + c] = mv;
    }

    const int8_t *Wpass = trits + OFF_WPASS;
    float apass = 0.0f;
    for (int c = 0; c < CH; c++) {
        if (Wpass[c] > 0) apass += pool[c];
        else if (Wpass[c] < 0) apass -= pool[c];
    }
    logits[81] = apass * scales[7] + bpass_val;

    /* Adel Geometric Value Head: Bilinear CP-Tensor -> SO(5)^2 Householder -> tanh */
    const int8_t *Wvu = trits + OFF_WVU;
    const int8_t *Wvv = trits + OFF_WVV;
    float z[V_DIM];
    for (int j = 0; j < V_DIM; j++) {
        float au = 0.0f, av = 0.0f;
        for (int i = 0; i < 2 * CH; i++) {
            float x = pool[i];
            int8_t qu = Wvu[i * V_DIM + j], qv = Wvv[i * V_DIM + j];
            if (qu > 0) au += x; else if (qu < 0) au -= x;
            if (qv > 0) av += x; else if (qv < 0) av -= x;
        }
        float u = au * scales[8] + bvu[j]; if (u < 0.0f) u = 0.0f;
        float v = fast_tanhf(av * scales[9] + bvv[j]);
        z[j] = u * v;
        if (save_vis) g_v_bilin[j] = z[j];
    }
    for (int k = 0; k < 2; k++) {
        for (int blk = 0; blk < 2; blk++) {
            const float *vk = V_weyl + (blk * 2 + k) * 5;
            float n2 = 1e-6f, dt = 0.0f;
            for (int d = 0; d < 5; d++) { n2 += vk[d] * vk[d]; dt += z[blk * 5 + d] * vk[d]; }
            float cf = 2.0f * dt / n2;
            for (int d = 0; d < 5; d++) z[blk * 5 + d] -= cf * vk[d];
        }
    }
    if (save_vis) for (int j = 0; j < V_DIM; j++) g_v_weyl[j] = z[j];

    const int8_t *Wvo = trits + OFF_WVO;
    float avo = 0.0f;
    for (int j = 0; j < V_DIM; j++) {
        if (Wvo[j] > 0) avo += z[j]; else if (Wvo[j] < 0) avo -= z[j];
    }
    *val_out = fast_tanhf(avo * scales[10] + bvo_val);
}

static float expand_node(int nid, const GoBoard *g, int save_vis) {
    MCTSNode *nd = &g_pool[nid];
    float logits[N_ACT], val = 0.0f;
    net_eval_board(g, logits, &val, save_vis);

    float max_l = -1e30f;
    int legal_np = 0;
    for (int a = 0; a < N_ACT; a++) {
        int leg = go_is_legal_internal(g, a);
        if (leg && a < 81 && go_is_true_eye(g, a, g->to_play)) leg = 0;
        nd->legal[a] = (uint8_t)leg;
        nd->child[a] = -1;
        nd->N[a] = 0;
        nd->W[a] = 0.0f;
        if (leg) {
            if (a < 81) legal_np++;
            if (logits[a] > max_l) max_l = logits[a];
        }
    }
    if (legal_np == 0) { nd->legal[81] = 1; max_l = logits[81]; }

    float sum_e = 0.0f;
    for (int a = 0; a < N_ACT; a++) {
        if (nd->legal[a]) { nd->P[a] = fast_expf(logits[a] - max_l); sum_e += nd->P[a]; }
        else nd->P[a] = 0.0f;
    }
    float inv = 1.0f / (sum_e + 1e-12f);
    for (int a = 0; a < N_ACT; a++) {
        nd->P[a] *= inv;
        if (save_vis) g_policy_probs[a] = nd->P[a];
    }
    nd->expanded = 1;
    return val;
}

WASM_EXPORT float eval_position(void) {
    if (!model_ready) return 0.5f;
    g_pool[0].visits = 0; g_pool[0].expanded = 0;
    float v = expand_node(0, &g_board, 1);
    float wr = 0.5f * (v + 1.0f);
    g_black_winrate = (g_board.to_play == 1) ? wr : (1.0f - wr);
    return g_black_winrate;
}

/* Run AlphaZero PUCT MCTS (`sims` neural evaluations), play best move, and return move 0..81 */
WASM_EXPORT int32_t ai_move(int32_t sims) {
    if (!model_ready) return -1;
    if (g_board.passes >= 2 || g_board.ply >= 160) return 81;

    g_n_nodes = 1;
    g_pool[0].visits = 0; g_pool[0].expanded = 0;
    float root_v = expand_node(0, &g_board, 1);

    /* If opponent passed & we are ahead, pass to finish cleanly */
    if (g_board.last_move == 81 && g_board.ply >= 24) {
        float sc = go_score_internal(&g_board, g_komi);
        float my_sc = (g_board.to_play == 1) ? sc : -sc;
        if (my_sc > 0.5f) {
            for (int a = 0; a < N_ACT; a++) g_mcts_visits[a] = (a == 81 ? sims : 0);
            g_black_winrate = (g_board.to_play == 1) ? 0.99f : 0.01f;
            go_play_internal(&g_board, 81);
            sync_meta();
            return 81;
        }
    }

    const float c_puct = 1.4f;
    for (int s = 0; s < sims; s++) {
        int path_n[160], path_a[160], depth = 0;
        int cur = 0;
        GoBoard b = g_board;

        while (g_pool[cur].expanded && depth < 150) {
            if (b.passes >= 2 || b.ply >= 150) break;
            MCTSNode *nd = &g_pool[cur];
            float sqn = fast_sqrtf((float)(nd->visits + 1));
            int best_a = 81;
            float best_u = -1e30f;
            for (int a = 0; a < N_ACT; a++) {
                if (!nd->legal[a]) continue;
                float qv = (nd->N[a] > 0) ? (nd->W[a] / (float)nd->N[a]) : 0.0f;
                float u = qv + c_puct * nd->P[a] * sqn / (1.0f + (float)nd->N[a]);
                if (u > best_u) { best_u = u; best_a = a; }
            }
            path_n[depth] = cur;
            path_a[depth] = best_a;
            depth++;
            go_play_internal(&b, best_a);

            if (nd->child[best_a] < 0) {
                if (g_n_nodes < MCTS_MAX_NODES) {
                    int cid = g_n_nodes++;
                    g_pool[cid].visits = 0; g_pool[cid].expanded = 0;
                    nd->child[best_a] = (int16_t)cid;
                    cur = cid;
                }
                break;
            }
            cur = nd->child[best_a];
        }

        float leaf_v = 0.0f;
        if (b.passes >= 2 || b.ply >= 150) {
            float sc = go_score_internal(&b, g_komi);
            float my_sc = (b.to_play == 1) ? sc : -sc;
            leaf_v = my_sc > 0.0f ? 1.0f : -1.0f;
        } else {
            leaf_v = expand_node(cur, &b, 0);
        }

        float v = -leaf_v;
        for (int d = depth - 1; d >= 0; d--) {
            MCTSNode *nd = &g_pool[path_n[d]];
            nd->visits++;
            nd->N[path_a[d]]++;
            nd->W[path_a[d]] += v;
            v = -v;
        }
    }

    int best_a = 81, best_n = -1;
    for (int a = 0; a < N_ACT; a++) {
        g_mcts_visits[a] = g_pool[0].N[a];
        if (!g_pool[0].legal[a]) continue;
        if (g_pool[0].N[a] > best_n) { best_n = g_pool[0].N[a]; best_a = a; }
    }
    float q_best = (best_n > 0) ? (g_pool[0].W[best_a] / (float)best_n) : root_v;
    float my_wr = 0.5f * (q_best + 1.0f);
    g_black_winrate = (g_board.to_play == 1) ? my_wr : (1.0f - my_wr);

    go_play_internal(&g_board, best_a);
    sync_meta();
    return best_a;
}

WASM_EXPORT float bench_eval(int32_t iters) {
    float logits[N_ACT], v = 0.0f, acc = 0.0f;
    for (int32_t i = 0; i < iters; i++) {
        net_eval_board(&g_board, logits, &v, 0);
        acc += v;
    }
    return acc;
}
