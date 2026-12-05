# home-cluster

A two-machine MPI cluster built from what was at home: a laptop on Wi-Fi and a desktop running Ubuntu in WSL2, plus the desktop's GTX 1070 through CUDA. Five programs, measured until the numbers made sense.

![Two galaxies merging](images/galaxies.webp)

*Two disk galaxies with dark matter halos merge into one elliptical galaxy: 150000 particles, every one pulling on every other, 3000 steps in 9 minutes on the GTX 1070 ([full video](images/galaxies.mp4)). The same merger with a million particles and the Barnes-Hut tree took 56 minutes on the desktop's CPU ([video](images/galaxies_1m.mp4)).*

| | Laptop | Desktop |
|---|---|---|
| CPU | i5-8265U, 4 cores / 8 threads | Ryzen 5 3600, 6 cores / 12 threads |
| OS | Ubuntu 26.04 | Ubuntu 26.04 in WSL2 on Windows 11 |
| Network | Wi-Fi 2.4 GHz | Ethernet |
| GPU | | GTX 1070 (CUDA 12.9) |

## What is in here

| Program | What it shows |
|---|---|
| `mandelbrot/mandelbrot_static.c` | Rows split evenly, results gathered at the end. The slowest rank decides the time. |
| `mandelbrot/mandelbrot_dynamic.c` | Master-worker: workers ask for chunks of rows, faster machines take more. Results stream back while others compute. |
| `hybrid/mandelbrot_hybrid.c` + `mandelbrot_gpu.cu` | The same with one GPU worker; each worker says how big a chunk it wants. |
| `nbody/galaxies.c` + `galaxies_gpu.cu` + `tree.c` | Two galaxies with dark matter halos merging. Direct N-body (N² forces, CPU or GPU) or a Barnes-Hut tree (N log N) with load balancing by measured time. Hierarchical exchange between machines; renders the video above straight into ffmpeg. |
| `life/life.c` | Game of Life with halo exchange: neighbours swap edge rows every step, like real simulation codes. Equal or speed-weighted row split. |
| `tools/pingpong.c` | Latency and bandwidth between two ranks. |
| `tools/hello.c` | Which rank runs where. |

Every version of Mandelbrot writes a bit-identical image (GPU included), Game of Life ends with the same checksum for any number of processes and any split, and the galaxy simulation conserves total energy to within 0.03% with direct forces (0.26% over a whole merger with the tree), so speedups are never bought with wrong answers.

## Results in short

Full tables in [docs/results.md](docs/results.md).

**Mandelbrot, 20000 iterations**

| | Time |
|---|---|
| desktop, 12 CPU processes | 6.08 s |
| laptop + desktop, static split | 6.07 s |
| laptop + desktop, dynamic split | 4.50 s |
| desktop GPU + desktop CPUs | 1.97 s |
| GPU alone, float | 0.23 s |

**Game of Life 12000x12000, ms per step**: desktop alone 81-82 every run; both machines 80-133 depending on Wi-Fi.

**Galaxies, 40000 stars, ms per step**

| | Time |
|---|---|
| laptop, 8 CPU processes | 374 |
| desktop, 12 CPU processes | 154 |
| both, `MPI_Allgatherv` | 1116-1260 |
| both, hierarchical exchange | 186-206 |
| desktop GPU | 12.6 |

**Galaxies, 1 million particles, seconds per step (desktop)**: direct on the GPU 6.44, Barnes-Hut tree on 12 CPU ranks 0.91.

What the numbers taught:

- **Too little work loses to the network.** With 2000 iterations the cluster took 1.45 s against 0.61 s for the desktop alone: computing got faster by 0.1 s, sending the 6 MB image over Wi-Fi cost 0.75 s.
- **Unequal machines need dynamic work sharing.** A static split made the desktop wait for the laptop; master-worker gave the desktop 60-74% of the rows and beat the desktop alone by 1.35x, about 91% of the ideal.
- **Chunk size is a trade-off.** One row per request: 2000 round trips over Wi-Fi. 200 rows: 10 chunks for 19 workers, and the heaviest one ran alone on a laptop core for 30 s.
- **Where rank 0 sits matters.** Moving the master to the desktop kept 11 workers off the Wi-Fi.
- **Tightly coupled code needs a good network.** Game of Life waits for the slowest edge exchange every step; a 12 KB row takes 10 ms on average and up to 70 ms here. Mandelbrot tolerated Wi-Fi, Game of Life did not. Supercomputers use interconnects with ~1 µs latency for this reason.
- **Rank placement matters.** Neighbouring ranks on the same machine: 2 of 20 boundaries cross Wi-Fi. Alternating machines: 16 of 20, and twice as slow.
- **Benchmarks must look like the real work.** Calibrating on a block that fits in cache overrated the laptop, whose memory is slower.
- **Collectives do not know your network.** `MPI_Allgatherv` over 20 ranks on two machines was 8x slower than one machine: its ring crossed Wi-Fi in almost every step. Gathering per machine first and swapping whole machine blocks once made it 6x faster.
- **Check the physics, not just the speed.** With too little softening, stars passing close to a core gained energy from nowhere: 23% drift over the collision. Fixing that cost nothing in speed.
- **A better algorithm beats better hardware.** The Barnes-Hut tree on the desktop's CPU handles a million particles 7x faster than the GPU computing all 10^12 pairs, at 0.4% force error.
- **The faster the computation, the more the network shows.** The tree cut computation 20x but not the data to exchange, so the two machines over Wi-Fi went from roughly even with the desktop alone to 3x slower than it.
- **One gaming GPU beats the CPU cluster**, and float is 10x faster than double on it (FP64 runs at 1/32 rate on a GTX 1070), at the cost of 0.36% changed pixels.
- **Measure more than once.** One Game of Life run at 63.8 ms/step looked like a win; repeating it showed noise.

![Game of Life](images/life.png)

## Running it

Both machines need OpenMPI (the same version), passwordless SSH from the machine you start on, and **this repo at the same absolute path**, because `mpirun` starts programs by path. With different user names, a symlink on the other machine makes the paths match (`sudo ln -s /home/<them> /home/<you>`).

```bash
make                              # CPU builds into bin/
cp hosts.example hosts            # put in your machines
scripts/deploy.sh desktop cuda    # copy to the other machine, build there (+ GPU build)

MPI="--use-hwthread-cpus --mca btl_tcp_if_include 192.168.0.0/24 --mca oob_tcp_if_include 192.168.0.0/24"
mpirun $MPI -np 20 --hostfile hosts ./bin/mandelbrot_dynamic 20000 10
mpirun $MPI -np 20 --hostfile hosts ./bin/mandelbrot_hybrid 20000 10 100 gpu
mpirun $MPI -np 20 --hostfile hosts ./bin/life 12000 12000 30 auto
mpirun $MPI -np 20 --hostfile hosts ./bin/galaxies 40000 100                 # direct N^2
mpirun $MPI -np 20 --hostfile hosts ./bin/galaxies 1000000 20 --tree          # Barnes-Hut
mpirun --use-hwthread-cpus -np 1 ./bin/galaxies 150000 3000 --gpu --every 3 --out galaxies.mp4   # GPU machine
mpirun --hostfile hosts -np 2 --map-by node ./bin/pingpong
```

`--use-hwthread-cpus` lets OpenMPI 5 count hyperthreads as slots. `btl_tcp_if_include` / `oob_tcp_if_include` keep MPI traffic on the home network instead of virtual interfaces. To put rank 0 on another machine, list it first in the hostfile. To alternate ranks between machines: `--map-by slot --rank-by node`.

The GPU build (`make cuda`) replaces `bin/mandelbrot_hybrid` and `bin/galaxies` on that machine only, so `mpirun` launches "the same" program everywhere while each machine runs its own build. Rank 0 writes `mandelbrot.pgm` on whichever machine it runs.

## Things that went wrong on the way

- **Windows blocks inbound connections to WSL2** in mirrored networking mode. SSH worked (it had its own rule), everything else timed out. Fix: a Hyper-V firewall rule for the home subnet, `New-NetFirewallHyperVRule ... -RemoteAddresses 192.168.0.0/24`.
- **Different paths on the two machines made `mpirun` hang** without an error. Per-host paths in MPMD syntax crashed `prterun`. The symlink above fixed it.
- **OpenMPI 5 counts cores, not threads**, and refuses more processes than cores without `--use-hwthread-cpus`. `--map-by node` failed with it; `--map-by slot --rank-by node` works.
- **WSL2 stores Linux in a virtual disk on C:**. The CUDA install filled C:, the filesystem went read-only mid-install and SSH died. Moving the distro to another drive and running `dpkg --configure -a` recovered it.
- **WSL2 shuts down when its last terminal closes**, even with SSH sessions running. Keep one open.
- **Ubuntu's own `nvidia-cuda-toolkit` package pulls in Linux driver libraries** that must not be installed inside WSL2 (the driver comes from Windows). NVIDIA's `wsl-ubuntu` repository has a toolkit without them.
- **CUDA 13 dropped Pascal**, so the GTX 1070 needs CUDA 12.9, which in turn does not support Ubuntu 26.04's gcc 15 or the newer glibc math declarations: `-ccbin g++-14 -Xcompiler -U_GNU_SOURCE`.
- **`nvcc` fuses `a*b+c` into FMA by default**, so GPU pixels differed from the CPU in the last bit. `--fmad=false` made the images identical.
