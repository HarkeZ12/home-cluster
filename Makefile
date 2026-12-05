# make        CPU builds of every program into bin/ (every machine)
# make cuda   rebuild bin/mandelbrot_hybrid with GPU support (only on the GPU machine)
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

PROGRAMS = hello pingpong mandelbrot_static mandelbrot_dynamic mandelbrot_hybrid life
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

cuda: | bin
	$(NVCC) $(NVCCFLAGS) -c hybrid/mandelbrot_gpu.cu -o bin/mandelbrot_gpu.o
	$(MPICC) $(CFLAGS) -DUSE_CUDA hybrid/mandelbrot_hybrid.c bin/mandelbrot_gpu.o \
		-L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lstdc++ -o bin/mandelbrot_hybrid

clean:
	rm -rf bin

.PHONY: all cuda clean
