/*
 * Adel-Tiny-MNIST: Freestanding Pure-C99 -> WebAssembly (wasm32) Inference Engine
 * ===============================================================================
 * Zero libc, zero Emscripten runtime, zero JS imports (~2.5 KB compiled .wasm!).
 *
 * Architecture (17,996 params | 17,830 1.58-bit trits = 3,566 B | 4,266 B total):
 *   1. Conv1 (5x5, 1->12, H=1 Ternary {-1,0,+1}, 0-mult) + ReLU + MaxPool 2x2 -> 12x12x12
 *   2. Conv2 (3x3, 12->20, H=1 Ternary {-1,0,+1}, 0-mult) + ReLU + MaxPool 2x2 -> 20x5x5
 *   3. Conv3 (3x3, 20->24, H=1 Ternary {-1,0,+1}, 0-mult) + ReLU               -> 24x3x3 (216)
 *   4. Adel Bilinear CP-Tensor (Law 13): u = ReLU(W_u h + b_u), v = tanh(W_v h + b_v), z = u * v
 *   5. Odd-Block SO(5)^5 Householder Reflection Fiber (Law 6): 5 blocks x 2 reflections (exact isometry)
 *   6. Linear Ternary Readout (25 -> 10) + Softmax
 *
 * Compile:
 *   clang --target=wasm32 --no-standard-libraries -O3 -flto \
 *         -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all \
 *         -o ../docs/demo/adel_mnist.wasm adel_mnist.c
 */

#include <stdint.h>

#define WASM_EXPORT __attribute__((visibility("default")))

#define N_TRITS      17830
#define N_PACKED     3566
#define N_FLOATS     172
#define MODEL_BYTES  (12 + N_PACKED + N_FLOATS * 4)

/* Offsets inside decoded int8_t trits[17830] */
#define OFF_W1 0
#define OFF_W2 300
#define OFF_W3 2460
#define OFF_WU 6780
#define OFF_WV 12180
#define OFF_WO 17580

/* Static linear memory buffers (zero heap allocation, zero copy from JS!) */
static uint8_t model_buf[8192];
static int8_t  trits[N_TRITS];

static float scales[6];
static float b1[12], b2[20], b3[24], bu[25], bv[25], v_weyl[50], bo[10];

/* Exposed activation tensors for real-time browser visualization */
static float input_img[28 * 28];
static float conv1_tmp[12 * 24 * 24];
static float pool1_out[12 * 12 * 12];
static float conv2_tmp[20 * 10 * 10];
static float pool2_out[20 * 5 * 5];
static float conv3_out[24 * 3 * 3];
static float bilinear_out[25];
static float weyl_out[25];
static float logits_out[10];
static float probs_out[10];

static int32_t model_ready = 0;

/* Exact IEEE-754 expf without libm (range reduction x = k*ln2 + r, deg-6 Horner) */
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
    /* Degree-6 polynomial for exp(r) on [-0.35, 0.35] (< 2e-7 rel err) */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union { uint32_t u; float f; } pow2;
    pow2.u = (uint32_t)(k + 127) << 23;
    return p * pow2.f;
}

static float fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    if (x >= 0.0f) {
        float e = fast_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    } else {
        float e = fast_expf(2.0f * x);
        return (e - 1.0f) / (e + 1.0f);
    }
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p) {
    union { uint32_t u; float f; } v;
    v.u = read_u32_le(p);
    return v.f;
}

/* Pointer exports for JS Float32Array / Uint8Array views into WASM linear memory */
WASM_EXPORT uint8_t* get_model_buf_ptr(void) { return model_buf; }
WASM_EXPORT float*   get_input_ptr(void)     { return input_img; }
WASM_EXPORT float*   get_conv1_ptr(void)     { return pool1_out; }
WASM_EXPORT float*   get_conv2_ptr(void)     { return pool2_out; }
WASM_EXPORT float*   get_conv3_ptr(void)     { return conv3_out; }
WASM_EXPORT float*   get_bilinear_ptr(void)  { return bilinear_out; }
WASM_EXPORT float*   get_weyl_ptr(void)      { return weyl_out; }
WASM_EXPORT float*   get_logits_ptr(void)    { return logits_out; }
WASM_EXPORT float*   get_probs_ptr(void)     { return probs_out; }

/* Decode ADL1 base-3 packed model from model_buf[0..len-1]. Returns 0 on success. */
WASM_EXPORT int32_t init_model(int32_t len) {
    if (len < MODEL_BYTES) return -1;
    if (model_buf[0] != 'A' || model_buf[1] != 'D' ||
        model_buf[2] != 'L' || model_buf[3] != '1') return -2;

    uint32_t n_trits  = read_u32_le(model_buf + 4);
    uint32_t n_floats = read_u32_le(model_buf + 8);
    if (n_trits != N_TRITS || n_floats != N_FLOATS) return -3;

    /* Unpack 5 trits per byte (base-3 -> {-1, 0, +1}) */
    const uint8_t *pk = model_buf + 12;
    int32_t idx = 0;
    for (int32_t b = 0; b < N_PACKED; b++) {
        uint32_t v = pk[b];
        for (int32_t j = 0; j < 5 && idx < N_TRITS; j++) {
            trits[idx++] = (int8_t)((int32_t)(v % 3u) - 1);
            v /= 3u;
        }
    }

    /* Unpack 172 float32 scales, biases, and SO(5)^5 Householder vectors */
    const uint8_t *fp = model_buf + 12 + N_PACKED;
    int32_t k = 0;
    for (int32_t i = 0; i < 6;  i++) scales[i] = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 12; i++) b1[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 20; i++) b2[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 24; i++) b3[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 25; i++) bu[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 25; i++) bv[i]     = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 50; i++) v_weyl[i] = read_f32_le(fp + 4 * (k++));
    for (int32_t i = 0; i < 10; i++) bo[i]     = read_f32_le(fp + 4 * (k++));

    model_ready = 1;
    return 0;
}

/* Generic zero-multiplication ternary 2D convolution + ReLU */
static void conv2d_ternary_relu(
    const float *in, int32_t C_in, int32_t H_in, int32_t W_in,
    const int8_t *W, float scale, const float *bias,
    int32_t C_out, int32_t K, float *out
) {
    const int32_t H_out = H_in - K + 1;
    const int32_t W_out = W_in - K + 1;
    const int32_t KK = K * K;

    for (int32_t oc = 0; oc < C_out; oc++) {
        const float b = bias[oc];
        float *out_ch = out + oc * (H_out * W_out);
        for (int32_t oh = 0; oh < H_out; oh++) {
            for (int32_t ow = 0; ow < W_out; ow++) {
                float acc = 0.0f;
                for (int32_t ic = 0; ic < C_in; ic++) {
                    const float *in_ch = in + ic * (H_in * W_in);
                    const int32_t w_base = ic * KK;
                    for (int32_t kr = 0; kr < K; kr++) {
                        const float *in_row = in_ch + (oh + kr) * W_in + ow;
                        const int32_t w_row = (w_base + kr * K) * C_out + oc;
                        for (int32_t kc = 0; kc < K; kc++) {
                            int8_t q = W[w_row + kc * C_out];
                            if (q > 0)      acc += in_row[kc];
                            else if (q < 0) acc -= in_row[kc];
                        }
                    }
                }
                float val = acc * scale + b;
                out_ch[oh * W_out + ow] = val > 0.0f ? val : 0.0f;
            }
        }
    }
}

static void maxpool2x2(const float *in, int32_t C, int32_t H, int32_t W, float *out) {
    const int32_t Ho = H >> 1;
    const int32_t Wo = W >> 1;
    for (int32_t c = 0; c < C; c++) {
        const float *ic = in + c * (H * W);
        float *oc = out + c * (Ho * Wo);
        for (int32_t r = 0; r < Ho; r++) {
            const float *r0 = ic + (2 * r) * W;
            const float *r1 = r0 + W;
            for (int32_t col = 0; col < Wo; col++) {
                int32_t c2 = col << 1;
                float m0 = r0[c2] > r0[c2 + 1] ? r0[c2] : r0[c2 + 1];
                float m1 = r1[c2] > r1[c2 + 1] ? r1[c2] : r1[c2 + 1];
                oc[r * Wo + col] = m0 > m1 ? m0 : m1;
            }
        }
    }
}

/* Full forward pass on input_img[784]. Returns predicted digit 0..9 (or -1 if uninitialized). */
WASM_EXPORT int32_t infer(void) {
    if (!model_ready) return -1;

    /* 1. Conv1 (5x5, 1->12, H=1 Ternary) + ReLU + MaxPool 2x2 -> 12x12x12 */
    conv2d_ternary_relu(input_img, 1, 28, 28, trits + OFF_W1, scales[0], b1, 12, 5, conv1_tmp);
    maxpool2x2(conv1_tmp, 12, 24, 24, pool1_out);

    /* 2. Conv2 (3x3, 12->20, H=1 Ternary) + ReLU + MaxPool 2x2 -> 20x5x5 */
    conv2d_ternary_relu(pool1_out, 12, 12, 12, trits + OFF_W2, scales[1], b2, 20, 3, conv2_tmp);
    maxpool2x2(conv2_tmp, 20, 10, 10, pool2_out);

    /* 3. Conv3 (3x3, 20->24, H=1 Ternary) + ReLU -> 24x3x3 = 216 */
    conv2d_ternary_relu(pool2_out, 20, 5, 5, trits + OFF_W3, scales[2], b3, 24, 3, conv3_out);

    /* 4. Adel Bilinear CP-Tensor Contraction (Law 13): 216 -> 25 = 5 x SO(5) */
    const int8_t *Wu = trits + OFF_WU;
    const int8_t *Wv = trits + OFF_WV;
    const float su = scales[3], sv = scales[4];
    for (int32_t j = 0; j < 25; j++) {
        float au = 0.0f, av = 0.0f;
        for (int32_t i = 0; i < 216; i++) {
            float x = conv3_out[i];
            int8_t qu = Wu[i * 25 + j];
            int8_t qv = Wv[i * 25 + j];
            if (qu > 0)      au += x;
            else if (qu < 0) au -= x;
            if (qv > 0)      av += x;
            else if (qv < 0) av -= x;
        }
        float u = au * su + bu[j];
        if (u < 0.0f) u = 0.0f;
        float v = fast_tanhf(av * sv + bv[j]);
        float z = u * v;
        bilinear_out[j] = z;
        weyl_out[j] = z;
    }

    /* 5. Odd-Block SO(5)^5 Householder Reflection Fiber (Law 6, exact isometry) */
    for (int32_t blk = 0; blk < 5; blk++) {
        float *z = weyl_out + blk * 5;
        for (int32_t k = 0; k < 2; k++) {
            const float *vk = v_weyl + (blk * 2 + k) * 5;
            float nv2 = 1e-6f;
            float dot = 0.0f;
            for (int32_t d = 0; d < 5; d++) {
                nv2 += vk[d] * vk[d];
                dot += z[d] * vk[d];
            }
            float coef = 2.0f * dot / nv2;
            for (int32_t d = 0; d < 5; d++) {
                z[d] -= coef * vk[d];
            }
        }
    }

    /* 6. Linear Ternary Readout (25 -> 10) + Softmax */
    const int8_t *Wo = trits + OFF_WO;
    const float so = scales[5];
    float max_l = -1e30f;
    int32_t best = 0;
    for (int32_t c = 0; c < 10; c++) {
        float acc = 0.0f;
        for (int32_t i = 0; i < 25; i++) {
            int8_t qo = Wo[i * 10 + c];
            if (qo > 0)      acc += weyl_out[i];
            else if (qo < 0) acc -= weyl_out[i];
        }
        float lg = acc * so + bo[c];
        logits_out[c] = lg;
        if (lg > max_l) {
            max_l = lg;
            best = c;
        }
    }

    float sum_e = 0.0f;
    for (int32_t c = 0; c < 10; c++) {
        float e = fast_expf(logits_out[c] - max_l);
        probs_out[c] = e;
        sum_e += e;
    }
    float inv_s = 1.0f / sum_e;
    for (int32_t c = 0; c < 10; c++) {
        probs_out[c] *= inv_s;
    }
    return best;
}

/* Run N back-to-back forward passes inside WASM for microsecond throughput benchmarking */
WASM_EXPORT int32_t infer_bench(int32_t iters) {
    int32_t pred = -1;
    for (int32_t i = 0; i < iters; i++) {
        pred = infer();
    }
    return pred;
}
