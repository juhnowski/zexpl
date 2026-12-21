// cuda/zeta_kernel.cu
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

constexpr double PI_VAL = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI_VAL;
constexpr double TWO_PI_E = TWO_PI * 2.71828182845904523536;

constexpr int BLOCK_SIZE = 256;
constexpr int HALO_SIZE = 128; // Перекрытие в shared memory (с запасом покрывает x <= 10.0)

constexpr double NN_MAX = 8.0;
constexpr int NN_BINS = 1600;
constexpr double NN_INV_BIN = NN_BINS / NN_MAX;

constexpr double R2_MAX = 10.0;
constexpr int R2_BINS = 2000;
constexpr double R2_INV_BIN = R2_BINS / R2_MAX;

constexpr double LEHMER_THRESHOLD = 0.004;
constexpr double MAX_GAP_THRESHOLD = 4.6;
constexpr int MAX_ANOMALIES_PER_CHUNK = 4096;

struct Anomaly {
    uint64_t global_index;
    double t_left;
    double t_right;
    double norm_gap;
    int kind; // 1 = LEHMER, 2 = WIDE_GAP
};

struct ChunkMetrics {
    uint64_t nn_hist[NN_BINS];
    uint64_t r2_hist[R2_BINS];
    uint64_t non_monotonic_count;
    uint64_t min_gap_bits;
    uint64_t max_gap_bits;
    uint32_t anomaly_count;
    Anomaly anomalies[MAX_ANOMALIES_PER_CHUNK];
};

__device__ __forceinline__ double unfold_zero(double t) {
    return (t / TWO_PI) * log(t / TWO_PI_E) + 0.875;
}

__global__ void analyze_zeros_kernel(
    const double* __restrict__ t_in,
    uint64_t total_len,
    uint64_t core_len,
    uint64_t base_global_idx,
    ChunkMetrics* __restrict__ out
) {
    __shared__ double s_t[BLOCK_SIZE + HALO_SIZE];
    __shared__ double s_u[BLOCK_SIZE + HALO_SIZE];
    __shared__ uint32_t s_nn_hist[NN_BINS];
    __shared__ uint32_t s_r2_hist[R2_BINS];

    // Обнуляем локальные гистограммы блока в shared memory
    for (int idx = threadIdx.x; idx < NN_BINS; idx += BLOCK_SIZE) {
        s_nn_hist[idx] = 0;
    }
    for (int idx = threadIdx.x; idx < R2_BINS; idx += BLOCK_SIZE) {
        s_r2_hist[idx] = 0;
    }

    uint64_t block_start = (uint64_t)blockIdx.x * BLOCK_SIZE;

    // Загружаем основной тайл + гало (256 + 128 элементов) и разворачиваем спектр
    for (int local_i = threadIdx.x; local_i < BLOCK_SIZE + HALO_SIZE; local_i += BLOCK_SIZE) {
        uint64_t g_idx = block_start + local_i;
        if (g_idx < total_len) {
            double val = t_in[g_idx];
            s_t[local_i] = val;
            s_u[local_i] = unfold_zero(val);
        } else {
            s_t[local_i] = 0.0;
            s_u[local_i] = 1e300;
        }
    }
    __syncthreads();

    uint64_t gid = block_start + threadIdx.x;
    if (gid < core_len && (gid + 1) < total_len) {
        double t_curr = s_t[threadIdx.x];
        double t_next = s_t[threadIdx.x + 1];

        if (t_next <= t_curr) {
            atomicAdd((unsigned long long*)&out->non_monotonic_count, 1ULL);
        }

        double u_curr = s_u[threadIdx.x];
        double gap = s_u[threadIdx.x + 1] - u_curr;

        if (gap >= 0.0) {
            // Положительные IEEE 754 double сохраняют порядок при побитовом сравнении uint64_t
            unsigned long long gap_bits = __double_as_longlong(gap);
            atomicMin((unsigned long long*)&out->min_gap_bits, gap_bits);
            atomicMax((unsigned long long*)&out->max_gap_bits, gap_bits);

            if (gap < NN_MAX) {
                int bin = (int)(gap * NN_INV_BIN);
                if (bin >= 0 && bin < NN_BINS) {
                    atomicAdd(&s_nn_hist[bin], 1U);
                }
            }

            if (gap < LEHMER_THRESHOLD || gap > MAX_GAP_THRESHOLD) {
                uint32_t slot = atomicAdd(&out->anomaly_count, 1U);
                if (slot < MAX_ANOMALIES_PER_CHUNK) {
                    out->anomalies[slot] = Anomaly{
                        base_global_idx + gid,
                        t_curr,
                        t_next,
                        gap,
                        (gap < LEHMER_THRESHOLD) ? 1 : 2
                    };
                }
            }
        }

        // Парная корреляция R2(x) в пределах shared memory
        int j = threadIdx.x + 1;
        bool done = false;
        while (j < BLOCK_SIZE + HALO_SIZE) {
            double dx = s_u[j] - u_curr;
            if (dx >= R2_MAX) {
                done = true;
                break;
            }
            if (dx >= 0.0) {
                int bin = (int)(dx * R2_INV_BIN);
                if (bin >= 0 && bin < R2_BINS) {
                    atomicAdd(&s_r2_hist[bin], 1U);
                }
            }
            j++;
        }

        // Редкий fallback в глобальную память при сверхвысокой локальной плотности (>128 нулей на dx < 10)
        if (!done) {
            uint64_t gj = block_start + BLOCK_SIZE + HALO_SIZE;
            while (gj < total_len) {
                double dx = unfold_zero(t_in[gj]) - u_curr;
                if (dx >= R2_MAX) break;
                if (dx >= 0.0) {
                    int bin = (int)(dx * R2_INV_BIN);
                    if (bin >= 0 && bin < R2_BINS) {
                        atomicAdd(&s_r2_hist[bin], 1U);
                    }
                }
                gj++;
            }
        }
    }
    __syncthreads();

    // Сброс локальных гистограмм блока в глобальную память
    for (int idx = threadIdx.x; idx < NN_BINS; idx += BLOCK_SIZE) {
        uint32_t count = s_nn_hist[idx];
        if (count > 0) {
            atomicAdd((unsigned long long*)&out->nn_hist[idx], (unsigned long long)count);
        }
    }
    for (int idx = threadIdx.x; idx < R2_BINS; idx += BLOCK_SIZE) {
        uint32_t count = s_r2_hist[idx];
        if (count > 0) {
            atomicAdd((unsigned long long*)&out->r2_hist[idx], (unsigned long long)count);
        }
    }
}

extern "C" {

int zeta_get_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

void* zeta_alloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) != cudaSuccess) return nullptr;
    return ptr;
}

void zeta_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int zeta_process_chunk_gpu(
    int device_id,
    const double* h_data,
    uint64_t total_len,
    uint64_t core_len,
    uint64_t base_global_idx,
    ChunkMetrics* h_out
) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;

    double* d_data = nullptr;
    ChunkMetrics* d_out = nullptr;
    size_t data_bytes = total_len * sizeof(double);

    if (cudaMalloc(&d_data, data_bytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_out, sizeof(ChunkMetrics)) != cudaSuccess) {
        cudaFree(d_data);
        return -3;
    }

    cudaMemset(d_out, 0, sizeof(ChunkMetrics));
    uint64_t init_min = 0x7FF0000000000000ULL; // +inf
    cudaMemcpy(&d_out->min_gap_bits, &init_min, sizeof(uint64_t), cudaMemcpyHostToDevice);

    cudaMemcpy(d_data, h_data, data_bytes, cudaMemcpyHostToDevice);

    int grid_size = (int)((core_len + BLOCK_SIZE - 1) / BLOCK_SIZE);
    analyze_zeros_kernel<<<grid_size, BLOCK_SIZE>>>(
        d_data, total_len, core_len, base_global_idx, d_out
    );

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_data);
        cudaFree(d_out);
        return -4;
    }

    cudaMemcpy(h_out, d_out, sizeof(ChunkMetrics), cudaMemcpyDeviceToHost);

    cudaFree(d_data);
    cudaFree(d_out);
    return 0;
}

} // extern "C"
