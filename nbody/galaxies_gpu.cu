/* Direct N-body forces on the GPU: one thread per star.
 *
 * Classic tiling: a block of 256 threads loads 256 stars into shared memory,
 * every thread adds their pull on its own star, then the block moves on to
 * the next 256. Each star's position is read from global memory once per
 * block instead of once per thread. */
#include <cuda_runtime.h>
#include <stdio.h>

#include "galaxies_gpu.h"

#define BLOCK 256

/* mode 0: acceleration into out[3*i..], mode 1: potential into out[i] */
template <int MODE>
__global__ void pairs(int first, int n, int N, const float4 *pos, float eps2, float *out) {
    __shared__ float4 tile[BLOCK];
    int i = blockIdx.x * BLOCK + threadIdx.x;
    float4 me = i < n ? pos[first + i] : make_float4(0, 0, 0, 0);
    float sx = 0, sy = 0, sz = 0, phi = 0;
    for (int base = 0; base < N; base += BLOCK) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = j < N ? pos[j] : make_float4(0, 0, 0, 0); /* mass 0 adds nothing */
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < BLOCK; k++) {
            float4 q = tile[k];
            float dx = q.x - me.x, dy = q.y - me.y, dz = q.z - me.z;
            float inv = rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
            if (MODE == 0) {
                float s = q.w * inv * inv * inv;
                sx += dx * s;
                sy += dy * s;
                sz += dz * s;
            } else {
                phi -= q.w * inv;
            }
        }
        __syncthreads();
    }
    if (i >= n) return;
    if (MODE == 0) {
        out[i] = sx, out[n + i] = sy, out[2 * n + i] = sz;
    } else {
        out[i] = phi + me.w * rsqrtf(eps2); /* remove the star's pull on itself */
    }
}

static float4 *h_pos, *d_pos;
static float *d_out;
static int cap_n, cap_out;
static char name[320];

extern "C" const char *gpu_name(void) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, 0);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    snprintf(name, sizeof name, "%s (%d SMs, compute %d.%d)", p.name, p.multiProcessorCount, p.major, p.minor);
    return name;
}

static int upload(int n, int N, const float *x, const float *y, const float *z, const float *m) {
    if (N > cap_n) {
        cudaFreeHost(h_pos);
        cudaFree(d_pos);
        if (cudaMallocHost(&h_pos, N * sizeof(float4)) != cudaSuccess) return 1;
        if (cudaMalloc(&d_pos, N * sizeof(float4)) != cudaSuccess) return 1;
        cap_n = N;
    }
    if (3 * n > cap_out) {
        cudaFree(d_out);
        if (cudaMalloc(&d_out, 3 * n * sizeof(float)) != cudaSuccess) return 1;
        cap_out = 3 * n;
    }
    for (int j = 0; j < N; j++) h_pos[j] = make_float4(x[j], y[j], z[j], m[j]);
    return cudaMemcpy(d_pos, h_pos, N * sizeof(float4), cudaMemcpyHostToDevice) != cudaSuccess;
}

extern "C" int gpu_accel(int first, int n, int N, const float *x, const float *y, const float *z, const float *m,
                         float eps2, float *ax, float *ay, float *az) {
    if (n <= 0) return 0;
    if (upload(n, N, x, y, z, m)) return 1;
    pairs<0><<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(first, n, N, d_pos, eps2, d_out);
    if (cudaGetLastError() != cudaSuccess) return 2;
    /* ax, ay, az are consecutive (one buffer of 3n) in galaxies.c */
    if (ay != ax + n || az != ay + n) return 4;
    return cudaMemcpy(ax, d_out, 3 * n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ? 3 : 0;
}

extern "C" int gpu_potential(int first, int n, int N, const float *x, const float *y, const float *z,
                             const float *m, float eps2, float *phi) {
    if (n <= 0) return 0;
    if (upload(n, N, x, y, z, m)) return 1;
    pairs<1><<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(first, n, N, d_pos, eps2, d_out);
    if (cudaGetLastError() != cudaSuccess) return 2;
    return cudaMemcpy(phi, d_out, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ? 3 : 0;
}
