# make        CPU builds of every program into bin/ (every machine)
# make cuda   rebuild bin/mandelbrot_hybrid and bin/galaxies with GPU support (only on the GPU machine)
# make clean

MPICC     ?= mpicc
CFLAGS    ?= -O2 -Wall

CUDA      ?= /usr/local/cuda-12.9
NVCC      ?= $(CUDA)/bin/nvcc
# CUDA 12.9 is the last release that supports Pascal (GTX 10xx, sm_61).
# --fmad=false keeps GPU results bit-identical to the CPU.
# -ccbin g++-14 and -U_GNU_SOURCE: CUDA 12.9 does not support gcc 15 or the
# newer glibc math declarations that ship with Ubuntu 26.04.
NVCCFLAGS ?= -O2 --fmad=false -arch=sm_61 -Wno-deprecated-gpu-targets -ccbin g++-14 -Xcompiler -U_GNU_SOURCE

PROGRAMS = hello pingpong mandelbrot_static mandelbrot_dynamic mandelbrot_hybrid life galaxies
BINS     = $(addprefix bin/,$(PROGRAMS))

all: $(BINS)

bin:
	mkdir -p bin

bin/hello: tools/hello.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/pingpong: tools/pingpong.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/mandelbrot_static: mandelbrot/mandelbrot_static.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/mandelbrot_dynamic: mandelbrot/mandelbrot_dynamic.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/mandelbrot_hybrid: hybrid/mandelbrot_hybrid.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/life: life/life.c | bin
	$(MPICC) $(CFLAGS) $< -o $@
# -march=native: each machine builds for its own CPU (AVX2 on both here);
# -ffast-math lets gcc vectorise 1/sqrtf and the sums in the force loop.
bin/galaxies: nbody/galaxies.c nbody/tree.c nbody/tree.h | bin
	$(MPICC) $(CFLAGS) -O3 -march=native -ffast-math nbody/galaxies.c nbody/tree.c -o $@ -lm

cuda: | bin
	$(NVCC) $(NVCCFLAGS) -c hybrid/mandelbrot_gpu.cu -o bin/mandelbrot_gpu.o
	$(MPICC) $(CFLAGS) -DUSE_CUDA hybrid/mandelbrot_hybrid.c bin/mandelbrot_gpu.o \
		-L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lstdc++ -o bin/mandelbrot_hybrid
	$(NVCC) $(NVCCFLAGS) -c nbody/galaxies_gpu.cu -o bin/galaxies_gpu.o
	$(MPICC) $(CFLAGS) -O3 -march=native -ffast-math -DUSE_CUDA nbody/galaxies.c nbody/tree.c bin/galaxies_gpu.o \
		-L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lstdc++ -lm -o bin/galaxies

clean:
	rm -rf bin

.PHONY: all cuda clean
