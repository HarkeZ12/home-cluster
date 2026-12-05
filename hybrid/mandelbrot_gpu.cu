/* Mandelbrot on the GPU: one CUDA thread per pixel.
 *
 * Build with --fmad=false: otherwise nvcc fuses a*b+c into a single FMA
 * instruction, results differ from the CPU in the last bit, and some pixels
 * on the edge of the set come out different. With it, the double version
 * produces a bit-identical image. */
#include <cuda_runtime.h>
#include <stdio.h>

#include "mandelbrot_gpu.h"

template <typename T>
__global__ void mandel(int start, int rows, int width, int height, int max_it, unsigned char *out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || r >= rows) return;
    int y = start + r;
    /* same expression as on the CPU, so the double version matches exactly */
    T cr = (T)(-2.2 + 3.2 * x / width), ci = (T)(-1.1 + 2.2 * y / height);
    T zr = 0, zi = 0;
    int i = 0;
    while (zr * zr + zi * zi < (T)4.0 && i < max_it) {
        T t = zr * zr - zi * zi + cr;
        zi = 2 * zr * zi + ci;
        zr = t;
        i++;
    }
    out[(size_t)r * width + x] = i == max_it ? 0 : (unsigned char)(255 - (i * 8) % 256);
}

static unsigned char *d_buf = NULL;
static size_t d_size = 0;
static char name[320];

extern "C" const char *gpu_name(void) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, 0);
    if (e != cudaSuccess) return cudaGetErrorString(e);
    snprintf(name, sizeof name, "%s (%d SMs, compute %d.%d)", p.name, p.multiProcessorCount, p.major, p.minor);
    return name;
}

extern "C" int gpu_rows(int start, int rows, int width, int height, int max_it, int use_float, unsigned char *out) {
    size_t n = (size_t)rows * width;
    if (n > d_size) {
        cudaFree(d_buf);
        if (cudaMalloc(&d_buf, n) != cudaSuccess) return 1;
        d_size = n;
    }
    dim3 block(32, 8), grid((width + 31) / 32, (rows + 7) / 8);
    if (use_float) mandel<float><<<grid, block>>>(start, rows, width, height, max_it, d_buf);
    else mandel<double><<<grid, block>>>(start, rows, width, height, max_it, d_buf);
    if (cudaGetLastError() != cudaSuccess) return 2;
    if (cudaMemcpy(out, d_buf, n, cudaMemcpyDeviceToHost) != cudaSuccess) return 3;
    return 0;
}
