/* GPU part of galaxies.c (implemented in galaxies_gpu.cu, built by `make cuda`). */
#ifndef GALAXIES_GPU_H
#define GALAXIES_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

/* Accelerations on stars [first, first+n) from all N stars. Returns 0 on success. */
int gpu_accel(int first, int n, int N, const float *x, const float *y, const float *z, const float *m, float eps2,
              float *ax, float *ay, float *az);

/* Potential (sum of -m_j / r over j != i) for stars [first, first+n). */
int gpu_potential(int first, int n, int N, const float *x, const float *y, const float *z, const float *m,
                  float eps2, float *phi);

const char *gpu_name(void);

#ifdef __cplusplus
}
#endif
#endif
