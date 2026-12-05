/* GPU part of the hybrid Mandelbrot (implemented in mandelbrot_gpu.cu,
 * compiled only on the machine that has CUDA). */
#ifndef MANDELBROT_GPU_H
#define MANDELBROT_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

/* Compute rows [start, start+rows) into out (rows*width bytes). Returns 0 on success. */
int gpu_rows(int start, int rows, int width, int height, int max_it, int use_float, unsigned char *out);

/* GPU name for printing, or the CUDA error message. */
const char *gpu_name(void);

#ifdef __cplusplus
}
#endif
#endif
