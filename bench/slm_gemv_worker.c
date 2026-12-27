/*
 * Track #2 (Rank 2) — Compiled Multi-Threaded AVX2+FMA Streaming Weight-Read GEMV Kernel
 * (Models Background CPU-SLM Decoding: e.g., Qwen2.5-3B Q4_K_M reading 1.93 GB weights/token)
 *
 * Supports:
 *   - mode "free"   : Unthrottled streaming across `n_threads` (used by G2, G3b, G6-OS SIGSTOP)
 *   - mode "static" : Static bandwidth duty-cycle cap (e.g., 30% active, modeling static Intel RDT MBA)
 *   - mode "atomic" : Cooperative Phase-Aware Atomic Retrieval Gate (G6-Atomic) —
 *                     polls a 64B cache-line-aligned atomic_int in POSIX shm every 2 MB AVX2 tile
 *                     (~0.15-0.25 ms response, zero syscall & zero IPI in common path),
 *                     allowing background SLM to use 100% of host cores + DDR between Recall bursts
 *                     and instantaneously yield 100% of cores + L3 + DDR during active Recalls.
 *
 * Compile: gcc -O3 -march=native -mavx2 -mfma -pthread bench/slm_gemv_worker.c -o /tmp/slm_gemv_worker
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    _Atomic int active_recalls;
    _Atomic int stop_flag;
    _Atomic uint64_t tiles_completed;
    _Atomic uint64_t bytes_streamed;
    _Atomic uint64_t gate_pauses;
} GateShm;

static volatile sig_atomic_t g_sigterm = 0;
static void on_sigterm(int sig) { (void)sig; g_sigterm = 1; }

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int tid;
    int n_threads;
    int pin_cpu;       /* >= 0 pins to exact CPU; -1 leaves unpinned (all cores) */
    int is_atomic;
    int is_static;
    int throttle_pct;
    float *weights;
    size_t n_tiles;
    size_t tile_floats;
    size_t tile_bytes;
    GateShm *shm;
    double sink;
} WorkerArg;

static void *worker_main(void *arg_p) {
    WorkerArg *a = (WorkerArg *)arg_p;
    if (a->pin_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(a->pin_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    const __m256 x0 = _mm256_set1_ps(0.125f);
    const __m256 x1 = _mm256_set1_ps(-0.075f);
    const __m256 x2 = _mm256_set1_ps(0.055f);
    const __m256 x3 = _mm256_set1_ps(0.095f);

    size_t tile_idx = (size_t)a->tid * (a->n_tiles / (size_t)a->n_threads);
    double local_sink = 0.0;

    while (!g_sigterm && atomic_load_explicit(&a->shm->stop_flag, memory_order_relaxed) == 0) {
        if (a->is_atomic && atomic_load_explicit(&a->shm->active_recalls, memory_order_acquire) > 0) {
            atomic_fetch_add_explicit(&a->shm->gate_pauses, 1, memory_order_relaxed);
            while (!g_sigterm &&
                   atomic_load_explicit(&a->shm->stop_flag, memory_order_relaxed) == 0 &&
                   atomic_load_explicit(&a->shm->active_recalls, memory_order_acquire) > 0) {
                /* Yield CPU & halt DDR streaming cleanly without burning bus traffic */
                struct timespec ts = {0, 80000}; /* 80 us */
                nanosleep(&ts, NULL);
            }
            continue;
        }

        double t0 = a->is_static ? now_sec() : 0.0;
        const float *base = a->weights + (tile_idx * a->tile_floats);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        /* 4-way unrolled AVX2+FMA streaming GEMV (128 bytes/iter) saturating L3/DDR bandwidth */
        for (size_t i = 0; i < a->tile_floats; i += 32) {
            __m256 v0 = _mm256_load_ps(base + i);
            __m256 v1 = _mm256_load_ps(base + i + 8);
            __m256 v2 = _mm256_load_ps(base + i + 16);
            __m256 v3 = _mm256_load_ps(base + i + 24);
            acc0 = _mm256_fmadd_ps(v0, x0, acc0);
            acc1 = _mm256_fmadd_ps(v1, x1, acc1);
            acc2 = _mm256_fmadd_ps(v2, x2, acc2);
            acc3 = _mm256_fmadd_ps(v3, x3, acc3);
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        float tmp[8];
        _mm256_storeu_ps(tmp, sum);
        local_sink += (double)(tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]);

        atomic_fetch_add_explicit(&a->shm->tiles_completed, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&a->shm->bytes_streamed, a->tile_bytes, memory_order_relaxed);
        tile_idx = (tile_idx + 1) % a->n_tiles;

        if (a->is_static && a->throttle_pct > 0 && a->throttle_pct < 100) {
            double dt = now_sec() - t0;
            double sleep_s = dt * ((100.0 - (double)a->throttle_pct) / (double)a->throttle_pct);
            if (sleep_s > 0.0) {
                struct timespec ts;
                ts.tv_sec = (time_t)sleep_s;
                ts.tv_nsec = (long)((sleep_s - (double)ts.tv_sec) * 1e9);
                nanosleep(&ts, NULL);
            }
        }
    }
    a->sink = local_sink;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <shm_path> <mode:free|static|atomic> <weight_mb> <throttle_pct> <n_threads> [pin_cpu_csv_or_-1]\n", argv[0]);
        return 1;
    }
    const char *shm_path = argv[1];
    const char *mode = argv[2];
    size_t weight_mb = (size_t)atol(argv[3]);
    int throttle_pct = atoi(argv[4]);
    int n_threads = atoi(argv[5]);
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;

    int pin_cpus[64];
    for (int i = 0; i < 64; i++) pin_cpus[i] = -1;
    if (argc >= 7 && strcmp(argv[6], "-1") != 0) {
        char *dup = strdup(argv[6]);
        int idx = 0;
        for (char *tok = strtok(dup, ","); tok && idx < 64; tok = strtok(NULL, ",")) {
            pin_cpus[idx++] = atoi(tok);
        }
        /* If fewer CPUs listed than threads, wrap around */
        for (int i = idx; i < n_threads && idx > 0; i++) {
            pin_cpus[i] = pin_cpus[i % idx];
        }
        free(dup);
    }

    signal(SIGTERM, on_sigterm);
    signal(SIGINT, on_sigterm);

    int fd = open(shm_path, O_RDWR);
    if (fd < 0) { perror("open shm"); return 2; }
    GateShm *shm = (GateShm *)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (shm == MAP_FAILED) { perror("mmap shm"); return 3; }
    close(fd);

    size_t n_bytes = weight_mb * 1024ULL * 1024ULL;
    size_t n_floats = n_bytes / sizeof(float);
    float *weights = NULL;
    if (posix_memalign((void **)&weights, 64, n_bytes) != 0) {
        perror("posix_memalign");
        return 4;
    }
    for (size_t i = 0; i < n_floats; i += 1024) {
        weights[i] = (float)((i % 17) - 8) * 0.01f;
    }

    /* 2 MB tile (~0.10-0.18 ms per tile with AVX2 -> ultra-fast sub-ms gate response!) */
    const size_t tile_floats = (2ULL * 1024ULL * 1024ULL) / sizeof(float);
    const size_t tile_bytes = tile_floats * sizeof(float);
    const size_t n_tiles = n_floats / tile_floats;

    int is_atomic = (strcmp(mode, "atomic") == 0);
    int is_static = (strcmp(mode, "static") == 0);

    pthread_t ths[64];
    WorkerArg args[64];
    for (int t = 0; t < n_threads; t++) {
        args[t].tid = t;
        args[t].n_threads = n_threads;
        args[t].pin_cpu = pin_cpus[t];
        args[t].is_atomic = is_atomic;
        args[t].is_static = is_static;
        args[t].throttle_pct = throttle_pct;
        args[t].weights = weights;
        args[t].n_tiles = n_tiles;
        args[t].tile_floats = tile_floats;
        args[t].tile_bytes = tile_bytes;
        args[t].shm = shm;
        args[t].sink = 0.0;
        pthread_create(&ths[t], NULL, worker_main, &args[t]);
    }

    printf("READY pid=%d weight_mb=%zu mode=%s threads=%d\n", getpid(), weight_mb, mode, n_threads);
    fflush(stdout);

    double total_sink = 0.0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(ths[t], NULL);
        total_sink += args[t].sink;
    }
    if (total_sink == 123456.789) fprintf(stderr, "%f\n", total_sink);
    free(weights);
    munmap(shm, 4096);
    return 0;
}
