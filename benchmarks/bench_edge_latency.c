/*
 * Native C99 Single-Threaded Inference Latency Microbenchmark for RL-Edge-DASH
 * Compares all 4 deployable Actor architectures at N=50 concurrent users:
 *   1. Centralized FP32  (1600 -> 400 -> 300 -> 300, float32 GEMV + ReLU)
 *   2. FP32-Matched      (50x [32 -> 16 -> 128 -> 64 -> 6], float32 + Hardtanh)
 *   3. INT8-Matched      (50x FP32 I/O + symmetric int8_t hidden layers, int32 acc)
 *   4. Proposed BNN      (50x FP32 I/O + bit-packed uint64_t XNOR-Popcount core)
 *
 * Portable across x86-64 (SSE4.2/AVX2 popcnt) and ARM Cortex-A (Raspberry Pi).
 * Compile: gcc -O3 -march=native -std=c99 -D_POSIX_C_SOURCE=200809L bench_edge_latency.c -lm -o bench_edge_latency
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define N_USERS     50
#define S_USER      32
#define S_GLOBAL    (N_USERS * S_USER)
#define A_USER      6
#define A_GLOBAL    (N_USERS * A_USER)

#define CENT_H1     400
#define CENT_H2     300

#define SH_E        16
#define SH_H1       128
#define SH_H2       64

#define H1_WORDS    2   /* 128 bits = 2 x uint64_t */
#define E_MASK      ((1ULL << SH_E) - 1ULL)

static inline float hardtanh(float x) {
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

static inline float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

static inline int argmax_f(const float *v, int len) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < len; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return best;
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t rng_state = 123456789u;
static inline float rand_uniform(float lo, float hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    float u = (float)(rng_state >> 8) / (float)(1u << 24);
    return lo + (hi - lo) * u;
}

/* ============================================================
 * Exported verification kernel (called via ctypes from Python)
 * Computes exact bit-packed BNN forward logits for `n_users`
 * ============================================================ */
void bnn_actor_forward_verify(
    int n_users,
    const float *inputs,          /* (n_users, 32) */
    const float *w1, const float *b1,     /* (16, 32), (16) */
    const uint64_t *w2_bits, const float *b2, /* (128, 1), (128) */
    const uint64_t *w3_bits, const float *b3, /* (64, 2), (64) */
    const float *w4, const float *b4,     /* (6, 64), (6) */
    float *logits_out             /* (n_users, 6) */
) {
    const float inv_sqrt_e = 1.0f / sqrtf((float)SH_E);
    const float inv_sqrt_h1 = 1.0f / sqrtf((float)SH_H1);

    for (int u = 0; u < n_users; ++u) {
        const float *x = inputs + u * S_USER;
        float h0[SH_E];
        uint64_t x2_bits = 0ULL;

        /* Layer 1: FP32 (32 -> 16) + Hardtanh + pack sign bits */
        for (int o = 0; o < SH_E; ++o) {
            const float *row = w1 + o * S_USER;
            float acc = b1[o];
            for (int i = 0; i < S_USER; ++i) acc += row[i] * x[i];
            float v = hardtanh(acc);
            h0[o] = v;
            if (v >= 0.0f) x2_bits |= (1ULL << o);
        }
        (void)h0;

        /* Layer 2: 1-bit XNOR-Popcount (16 -> 128) + scale + bias + Hardtanh + pack */
        uint64_t x3_bits[H1_WORDS] = {0ULL, 0ULL};
        for (int o = 0; o < SH_H1; ++o) {
            uint64_t xnor = (~(x2_bits ^ w2_bits[o])) & E_MASK;
            int pop = __builtin_popcountll(xnor);
            float dot = (float)(2 * pop - SH_E) * inv_sqrt_e;
            float v = hardtanh(dot + b2[o]);
            if (v >= 0.0f) {
                x3_bits[o >> 6] |= (1ULL << (o & 63));
            }
        }

        /* Layer 3: 1-bit XNOR-Popcount (128 -> 64) + scale + bias + Hardtanh */
        float h2[SH_H2];
        for (int o = 0; o < SH_H2; ++o) {
            const uint64_t *wr = w3_bits + o * H1_WORDS;
            int pop = __builtin_popcountll(~(x3_bits[0] ^ wr[0]))
                    + __builtin_popcountll(~(x3_bits[1] ^ wr[1]));
            float dot = (float)(2 * pop - SH_H1) * inv_sqrt_h1;
            h2[o] = hardtanh(dot + b3[o]);
        }

        /* Layer 4: FP32 (64 -> 6) */
        float *out = logits_out + u * A_USER;
        for (int o = 0; o < A_USER; ++o) {
            const float *row = w4 + o * SH_H2;
            float acc = b4[o];
            for (int i = 0; i < SH_H2; ++i) acc += row[i] * h2[i];
            out[o] = acc;
        }
    }
}

/* ============================================================
 * Benchmark Kernel 1: Centralized FP32 (1600 -> 400 -> 300 -> 300)
 * ============================================================ */
typedef struct {
    float w1[CENT_H1 * S_GLOBAL];
    float b1[CENT_H1];
    float w2[CENT_H2 * CENT_H1];
    float b2[CENT_H2];
    float w3[A_GLOBAL * CENT_H2];
    float b3[A_GLOBAL];
} CentFP32Weights;

static int cent_fp32_step(const CentFP32Weights *w, const float *x, int *actions) {
    static float h1[CENT_H1];
    static float h2[CENT_H2];
    static float out[A_GLOBAL];

    for (int o = 0; o < CENT_H1; ++o) {
        const float *row = w->w1 + o * S_GLOBAL;
        float acc = w->b1[o];
        for (int i = 0; i < S_GLOBAL; ++i) acc += row[i] * x[i];
        h1[o] = relu(acc);
    }
    for (int o = 0; o < CENT_H2; ++o) {
        const float *row = w->w2 + o * CENT_H1;
        float acc = w->b2[o];
        for (int i = 0; i < CENT_H1; ++i) acc += row[i] * h1[i];
        h2[o] = relu(acc);
    }
    for (int o = 0; o < A_GLOBAL; ++o) {
        const float *row = w->w3 + o * CENT_H2;
        float acc = w->b3[o];
        for (int i = 0; i < CENT_H2; ++i) acc += row[i] * h2[i];
        out[o] = acc;
    }
    int sum = 0;
    for (int u = 0; u < N_USERS; ++u) {
        actions[u] = argmax_f(out + u * A_USER, A_USER);
        sum += actions[u];
    }
    return sum;
}

/* ============================================================
 * Benchmark Kernel 2: Shared Per-User FP32-Matched
 * ============================================================ */
typedef struct {
    float w1[SH_E * S_USER];
    float b1[SH_E];
    float w2[SH_H1 * SH_E];
    float b2[SH_H1];
    float w3[SH_H2 * SH_H1];
    float b3[SH_H2];
    float w4[A_USER * SH_H2];
    float b4[A_USER];
} SharedFP32Weights;

static int shared_fp32_step(const SharedFP32Weights *w, const float *x_all, int *actions) {
    float h0[SH_E], h1[SH_H1], h2[SH_H2], out[A_USER];
    int sum = 0;
    for (int u = 0; u < N_USERS; ++u) {
        const float *x = x_all + u * S_USER;
        for (int o = 0; o < SH_E; ++o) {
            const float *row = w->w1 + o * S_USER;
            float acc = w->b1[o];
            for (int i = 0; i < S_USER; ++i) acc += row[i] * x[i];
            h0[o] = hardtanh(acc);
        }
        for (int o = 0; o < SH_H1; ++o) {
            const float *row = w->w2 + o * SH_E;
            float acc = w->b2[o];
            for (int i = 0; i < SH_E; ++i) acc += row[i] * h0[i];
            h1[o] = hardtanh(acc);
        }
        for (int o = 0; o < SH_H2; ++o) {
            const float *row = w->w3 + o * SH_H1;
            float acc = w->b3[o];
            for (int i = 0; i < SH_H1; ++i) acc += row[i] * h1[i];
            h2[o] = hardtanh(acc);
        }
        for (int o = 0; o < A_USER; ++o) {
            const float *row = w->w4 + o * SH_H2;
            float acc = w->b4[o];
            for (int i = 0; i < SH_H2; ++i) acc += row[i] * h2[i];
            out[o] = acc;
        }
        actions[u] = argmax_f(out, A_USER);
        sum += actions[u];
    }
    return sum;
}

/* ============================================================
 * Benchmark Kernel 3: Shared Per-User INT8-Matched
 * ============================================================ */
typedef struct {
    float w1[SH_E * S_USER];
    float b1[SH_E];
    int8_t w2[SH_H1 * SH_E];
    float s2[SH_H1];
    float b2[SH_H1];
    int8_t w3[SH_H2 * SH_H1];
    float s3[SH_H2];
    float b3[SH_H2];
    float w4[A_USER * SH_H2];
    float b4[A_USER];
} SharedINT8Weights;

static int shared_int8_step(const SharedINT8Weights *w, const float *x_all, int *actions) {
    float h0[SH_E], h1[SH_H1], h2[SH_H2], out[A_USER];
    int8_t q0[SH_E], q1[SH_H1];
    int sum = 0;
    for (int u = 0; u < N_USERS; ++u) {
        const float *x = x_all + u * S_USER;
        float amax0 = 1e-8f;
        for (int o = 0; o < SH_E; ++o) {
            const float *row = w->w1 + o * S_USER;
            float acc = w->b1[o];
            for (int i = 0; i < S_USER; ++i) acc += row[i] * x[i];
            float v = hardtanh(acc);
            h0[o] = v;
            float av = fabsf(v);
            if (av > amax0) amax0 = av;
        }
        float inv_sa0 = 127.0f / amax0;
        float sa0 = amax0 / 127.0f;
        for (int i = 0; i < SH_E; ++i) q0[i] = (int8_t)lrintf(h0[i] * inv_sa0);

        float amax1 = 1e-8f;
        for (int o = 0; o < SH_H1; ++o) {
            const int8_t *row = w->w2 + o * SH_E;
            int32_t acc = 0;
            for (int i = 0; i < SH_E; ++i) acc += (int32_t)row[i] * (int32_t)q0[i];
            float v = hardtanh((float)acc * (sa0 * w->s2[o]) + w->b2[o]);
            h1[o] = v;
            float av = fabsf(v);
            if (av > amax1) amax1 = av;
        }
        float inv_sa1 = 127.0f / amax1;
        float sa1 = amax1 / 127.0f;
        for (int i = 0; i < SH_H1; ++i) q1[i] = (int8_t)lrintf(h1[i] * inv_sa1);

        for (int o = 0; o < SH_H2; ++o) {
            const int8_t *row = w->w3 + o * SH_H1;
            int32_t acc = 0;
            for (int i = 0; i < SH_H1; ++i) acc += (int32_t)row[i] * (int32_t)q1[i];
            h2[o] = hardtanh((float)acc * (sa1 * w->s3[o]) + w->b3[o]);
        }
        for (int o = 0; o < A_USER; ++o) {
            const float *row = w->w4 + o * SH_H2;
            float acc = w->b4[o];
            for (int i = 0; i < SH_H2; ++i) acc += row[i] * h2[i];
            out[o] = acc;
        }
        actions[u] = argmax_f(out, A_USER);
        sum += actions[u];
    }
    return sum;
}

/* ============================================================
 * Benchmark Kernel 4: Proposed Bit-Packed 1-bit BNN
 *   True packed weight storage:
 *     L2: 128 x 16 bits = 256 bytes (128 x uint16_t)
 *     L3:  64 x 128 bits = 1,024 bytes (64 x 2 x uint64_t)
 *   Total deployed struct = 5,720 bytes = 5.586 KB (matches Python!)
 * ============================================================ */
typedef struct {
    float w1[SH_E * S_USER];       /* 2,048 B */
    float b1[SH_E];                /*    64 B */
    uint16_t w2[SH_H1];            /*   256 B (packed 1-bit) */
    float b2[SH_H1];               /*   512 B */
    uint64_t w3[SH_H2 * H1_WORDS]; /* 1,024 B (packed 1-bit) */
    float b3[SH_H2];               /*   256 B */
    float w4[A_USER * SH_H2];      /* 1,536 B */
    float b4[A_USER];              /*    24 B */
} SharedBNNWeights;

static int shared_bnn_step(const SharedBNNWeights *w, const float *x_all, int *actions) {
    const float inv_sqrt_e = 1.0f / sqrtf((float)SH_E);
    const float inv_sqrt_h1 = 1.0f / sqrtf((float)SH_H1);
    float h2[SH_H2], out[A_USER];
    int sum = 0;

    for (int u = 0; u < N_USERS; ++u) {
        const float *x = x_all + u * S_USER;
        uint16_t x2_bits = 0;
        for (int o = 0; o < SH_E; ++o) {
            const float *row = w->w1 + o * S_USER;
            float acc = w->b1[o];
            for (int i = 0; i < S_USER; ++i) acc += row[i] * x[i];
            if (acc >= 0.0f) x2_bits |= (uint16_t)(1u << o);
        }

        uint64_t x3_bits[H1_WORDS] = {0ULL, 0ULL};
        for (int o = 0; o < SH_H1; ++o) {
            uint16_t xnor = (uint16_t)(~(x2_bits ^ w->w2[o]));
            int pop = __builtin_popcount((unsigned int)xnor);
            float v = (float)(2 * pop - SH_E) * inv_sqrt_e + w->b2[o];
            if (v >= 0.0f) x3_bits[o >> 6] |= (1ULL << (o & 63));
        }

        for (int o = 0; o < SH_H2; ++o) {
            const uint64_t *wr = w->w3 + o * H1_WORDS;
            int pop = __builtin_popcountll(~(x3_bits[0] ^ wr[0]))
                    + __builtin_popcountll(~(x3_bits[1] ^ wr[1]));
            h2[o] = hardtanh((float)(2 * pop - SH_H1) * inv_sqrt_h1 + w->b3[o]);
        }

        for (int o = 0; o < A_USER; ++o) {
            const float *row = w->w4 + o * SH_H2;
            float acc = w->b4[o];
            for (int i = 0; i < SH_H2; ++i) acc += row[i] * h2[i];
            out[o] = acc;
        }
        actions[u] = argmax_f(out, A_USER);
        sum += actions[u];
    }
    return sum;
}

static void calc_mean_std(const double *vals, int n, double *mean, double *std) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m += vals[i];
    m /= n;
    double v = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = vals[i] - m;
        v += d * d;
    }
    *mean = m;
    *std = (n > 1) ? sqrt(v / (n - 1)) : 0.0;
}

int main(void) {
    static CentFP32Weights w_cent;
    static SharedFP32Weights w_fp32;
    static SharedINT8Weights w_int8;
    static SharedBNNWeights w_bnn;
    static float inputs[S_GLOBAL];
    int actions[N_USERS];

    /* Populate weights deterministically */
    for (int i = 0; i < S_GLOBAL; ++i) inputs[i] = rand_uniform(0.0f, 1.0f);
    for (size_t i = 0; i < sizeof(w_cent.w1) / sizeof(float); ++i) w_cent.w1[i] = rand_uniform(-0.1f, 0.1f);
    for (size_t i = 0; i < sizeof(w_cent.w2) / sizeof(float); ++i) w_cent.w2[i] = rand_uniform(-0.1f, 0.1f);
    for (size_t i = 0; i < sizeof(w_cent.w3) / sizeof(float); ++i) w_cent.w3[i] = rand_uniform(-0.1f, 0.1f);

    for (size_t i = 0; i < sizeof(w_fp32.w1) / sizeof(float); ++i) {
        float v = rand_uniform(-0.2f, 0.2f);
        w_fp32.w1[i] = v; w_int8.w1[i] = v; w_bnn.w1[i] = v;
    }
    for (size_t i = 0; i < sizeof(w_fp32.w2) / sizeof(float); ++i) {
        w_fp32.w2[i] = rand_uniform(-0.2f, 0.2f);
        w_int8.w2[i] = (int8_t)(rand_uniform(-127.0f, 127.0f));
    }
    for (size_t i = 0; i < sizeof(w_fp32.w3) / sizeof(float); ++i) {
        w_fp32.w3[i] = rand_uniform(-0.2f, 0.2f);
        w_int8.w3[i] = (int8_t)(rand_uniform(-127.0f, 127.0f));
    }
    for (size_t i = 0; i < sizeof(w_fp32.w4) / sizeof(float); ++i) {
        float v = rand_uniform(-0.2f, 0.2f);
        w_fp32.w4[i] = v; w_int8.w4[i] = v; w_bnn.w4[i] = v;
    }
    for (int i = 0; i < SH_H1; ++i) {
        w_int8.s2[i] = 1.0f / 127.0f;
        w_bnn.w2[i] = (uint16_t)(rand_uniform(0.0f, 65535.0f));
    }
    for (int i = 0; i < SH_H2; ++i) {
        w_int8.s3[i] = 1.0f / 127.0f;
        w_bnn.w3[i * H1_WORDS + 0] = ((uint64_t)rng_state << 32) ^ (uint64_t)(rng_state * 2654435761u);
        rng_state = rng_state * 1664525u + 1013904223u;
        w_bnn.w3[i * H1_WORDS + 1] = ((uint64_t)rng_state << 32) ^ (uint64_t)(rng_state * 2246822519u);
    }

    const int WARMUP_CENT = 200;
    const int ITERS_CENT  = 2000;
    const int WARMUP_SH   = 2000;
    const int ITERS_SH    = 20000;
    const int TRIALS      = 5;
    volatile int sink = 0;

    double t_cent[TRIALS], t_fp32[TRIALS], t_int8[TRIALS], t_bnn[TRIALS];

    for (int i = 0; i < WARMUP_CENT; ++i) sink += cent_fp32_step(&w_cent, inputs, actions);
    for (int tr = 0; tr < TRIALS; ++tr) {
        double t0 = now_us();
        for (int i = 0; i < ITERS_CENT; ++i) sink += cent_fp32_step(&w_cent, inputs, actions);
        t_cent[tr] = (now_us() - t0) / ITERS_CENT;
    }

    for (int i = 0; i < WARMUP_SH; ++i) sink += shared_fp32_step(&w_fp32, inputs, actions);
    for (int tr = 0; tr < TRIALS; ++tr) {
        double t0 = now_us();
        for (int i = 0; i < ITERS_SH; ++i) sink += shared_fp32_step(&w_fp32, inputs, actions);
        t_fp32[tr] = (now_us() - t0) / ITERS_SH;
    }

    for (int i = 0; i < WARMUP_SH; ++i) sink += shared_int8_step(&w_int8, inputs, actions);
    for (int tr = 0; tr < TRIALS; ++tr) {
        double t0 = now_us();
        for (int i = 0; i < ITERS_SH; ++i) sink += shared_int8_step(&w_int8, inputs, actions);
        t_int8[tr] = (now_us() - t0) / ITERS_SH;
    }

    for (int i = 0; i < WARMUP_SH; ++i) sink += shared_bnn_step(&w_bnn, inputs, actions);
    for (int tr = 0; tr < TRIALS; ++tr) {
        double t0 = now_us();
        for (int i = 0; i < ITERS_SH; ++i) sink += shared_bnn_step(&w_bnn, inputs, actions);
        t_bnn[tr] = (now_us() - t0) / ITERS_SH;
    }

    double m_cent, s_cent, m_fp32, s_fp32, m_int8, s_int8, m_bnn, s_bnn;
    calc_mean_std(t_cent, TRIALS, &m_cent, &s_cent);
    calc_mean_std(t_fp32, TRIALS, &m_fp32, &s_fp32);
    calc_mean_std(t_int8, TRIALS, &m_int8, &s_int8);
    calc_mean_std(t_bnn, TRIALS, &m_bnn, &s_bnn);

    size_t sz_cent = sizeof(w_cent);
    size_t sz_fp32 = sizeof(w_fp32);
    size_t sz_int8 = sizeof(w_int8);
    size_t sz_bnn  = sizeof(w_bnn);

    printf("{\n");
    printf("  \"sink\": %d,\n", (int)sink);
    printf("  \"num_users\": %d,\n", N_USERS);
    printf("  \"trials\": %d,\n", TRIALS);
    printf("  \"models\": {\n");
    printf("    \"Centralized FP32\": {\"bytes\": %zu, \"kb\": %.3f, \"latency_us_mean\": %.4f, \"latency_us_std\": %.4f},\n",
           sz_cent, sz_cent / 1024.0, m_cent, s_cent);
    printf("    \"FP32-Matched\":     {\"bytes\": %zu, \"kb\": %.3f, \"latency_us_mean\": %.4f, \"latency_us_std\": %.4f},\n",
           sz_fp32, sz_fp32 / 1024.0, m_fp32, s_fp32);
    printf("    \"INT8-Matched\":     {\"bytes\": %zu, \"kb\": %.3f, \"latency_us_mean\": %.4f, \"latency_us_std\": %.4f},\n",
           sz_int8, sz_int8 / 1024.0, m_int8, s_int8);
    printf("    \"Proposed BNN\":     {\"bytes\": %zu, \"kb\": %.3f, \"latency_us_mean\": %.4f, \"latency_us_std\": %.4f}\n",
           sz_bnn, sz_bnn / 1024.0, m_bnn, s_bnn);
    printf("  }\n");
    printf("}\n");
    return 0;
}
