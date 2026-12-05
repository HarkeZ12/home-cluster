# Results

All numbers measured on 2026-12-05 with OpenMPI 5.0.10 and `--use-hwthread-cpus`.

| | Laptop | Desktop |
|---|---|---|
| CPU | Intel i5-8265U, 4 cores / 8 threads | AMD Ryzen 5 3600, 6 cores / 12 threads |
| OS | Ubuntu 26.04 | Ubuntu 26.04 in WSL2 (mirrored networking) on Windows 11 |
| Network | Wi-Fi, 2.4 GHz, -64 dBm | Ethernet |
| GPU | | NVIDIA GTX 1070, 8 GB, CUDA 12.9 |

## Network (tools/pingpong.c)

| Message | RTT avg | RTT max | Throughput |
|---|---|---|---|
| 1 B | ~2 ms | ~15-20 ms | |
| 12 KB (one Game of Life row) | ~10 ms | ~70 ms | ~16-19 Mbit/s |
| 1 MB | ~640-930 ms | up to 4 s | ~18-26 Mbit/s |

Average latency is bad, the tail is worse, and both decide how well tightly coupled programs scale.

## Mandelbrot, 3000x2000 image (6 MB)

Every version produces a bit-identical image (same MD5), including the GPU one.

### Light: 2000 iterations

| Configuration | Total |
|---|---|
| laptop, 1 process | 9.02 s |
| laptop, 8 | 1.25 s |
| desktop, 1 | 6.57 s |
| desktop, 12 | 0.61 s |
| both, 20, static | 1.45 s (compute 0.50 s + sending the image over Wi-Fi 0.75 s) |
| both, 20, dynamic, master on laptop | 0.67 s |
| both, 20, dynamic, master on desktop | 0.62 s |

Too little work: the network eats the whole gain and the cluster never beats the desktop alone.
(The laptop on battery needed 15.8 s for the single-process run instead of 9.0 s.)

### Heavy: 20000 iterations

| Configuration | Total | vs. desktop alone |
|---|---|---|
| laptop, 8 | 12.63 s | |
| desktop, 12 | 6.08 s | 1.00x |
| both, 20, static | 6.07 s | 1.00x: laptop ranks take 5.1 s, desktop ranks 4.2-4.6 s and then wait |
| both, 20, dynamic, master on laptop, chunk 10 | 4.69 s | 1.30x |
| **both, 20, dynamic, master on desktop, chunk 10** | **4.50 s** | **1.35x** |
| ideal (sum of both machines' speeds) | ~4.1 s | 1.48x |

With the master on the desktop its 11 local workers talk to it without crossing Wi-Fi; the desktop then does 74% of the rows.

### Chunk size (dynamic, 20000 iterations, master on laptop)

| Rows per chunk | Total | Why |
|---|---|---|
| 1 | 5.10 s | 2000 round trips over Wi-Fi; desktop workers sit waiting for the master |
| 10 | 4.69 s | good balance |
| 50 | 7.43 s | a laptop worker picks up a heavy chunk near the end and everyone waits for it |
| 200 | 30.81 s | only 10 chunks for 19 workers; the heaviest one lands on a laptop core alone |

### MPI + CUDA (hybrid/), 20000 iterations

| Configuration | Total | vs. desktop CPU |
|---|---|---|
| desktop CPU, 11 workers | 6.30 s | 1x |
| best CPU-only cluster (above) | 4.50 s | 1.4x |
| GPU alone, double, 100-row chunks | 2.48 s | 2.5x |
| GPU alone, double, whole image at once | 2.24 s | 2.8x |
| desktop GPU + 10 CPU workers, double | **1.97 s** | **3.2x** |
| GPU + desktop CPUs + laptop CPUs, double | 2.04 s | 3.1x |
| **GPU alone, float** | **0.23 s** | **27x** |

- With 100-row GPU chunks and 10-row CPU chunks the GPU took 58-62% of the image on its own; nobody told it to.
- The GTX 1070 is a gaming card: double precision runs at 1/32 of single precision, so float is 10x faster.
- float changes 0.36% of the pixels (131 of them switch between inside and outside the set). Invisible at this zoom, wrong at a deep zoom.
- Once the GPU is in, the laptop no longer helps: its last chunks over Wi-Fi arrive after everyone else is done.

## Game of Life with halo exchange (life/)

The checksum is identical for 1, 5, 8, 12 and 20 processes and every distribution.

### 6000x6000, 100 steps

| Configuration | ms / step |
|---|---|
| laptop, 8 | 40.3 |
| desktop, 12 | 18.6 |
| both, 20, equal rows | 29.1 |
| both, 20, auto (speed-weighted rows) | 18.5 - 38.5 depending on Wi-Fi |
| both, 20, auto, ranks alternating between machines (16 of 20 boundaries over Wi-Fi) | 47.5 |

### 12000x12000, 30 steps, three runs each

| Configuration | ms / step |
|---|---|
| laptop, 8 | 237.7 |
| desktop, 12 | 81.3, 82.3, 82.0 (steady) |
| both, 20, auto | 80.0, 105.4, 98.0 (once 63.8) |
| both, 20, equal | 80.0, 133.2, 130.2 |
| both, 20, auto, alternating | 101.2 |

- The first version of `auto` measured speed on a 64-row block that fits in the CPU cache and overrated the laptop, which then took the longest. The laptop's memory is slower: for a 4x larger grid it needs 5.9x longer, the desktop 4.4x. Measuring on a block of the real size fixed the balance (1.5 s compute on both machines).
- Every step waits for the slowest exchange. With a 10 ms average and 70 ms worst case per 12 KB row, the two-machine run is erratic and on average no faster than the desktop alone.
- Turning off Wi-Fi power saving made no measurable difference.
- One lucky run at 63.8 ms/step looked like a clear win. Three repetitions showed it was noise.

## Colliding galaxies: direct N-body (nbody/)

Two disk galaxies (heavy core + disk of stars each) on a bound orbit, every star pulling on every other star: N² pairs per step, leapfrog integration. The check is total energy, which must stay constant.

### Getting the physics right

Energy drift over the whole collision (4000 stars, t = 0 to 36):

| Time step | Softening | Drift |
|---|---|---|
| 0.015 | 0.05 | **23.2%** (stars passing close to a core get kicked out with energy from nowhere) |
| 0.0075 | 0.05 | 0.20% (works, but twice the steps) |
| 0.01 | 0.1 | 0.011% |
| **0.015** | **0.1** | **0.002%** (used) |

### 40000 stars, ms per step

| Configuration | ms / step | G interactions/s |
|---|---|---|
| laptop, 8 | 374 | 4.3 |
| desktop, 12 | **154** | 10.4 |
| both, 20, flat `MPI_Allgatherv` | 1116-1260 | 1.3-1.4 |
| both, 20, hierarchical exchange | 186-206 | 7.8-8.6 |
| desktop GPU (GTX 1070) | **12.6** | **127** |
| desktop GPU + 11 CPU ranks | 25.3 | 63 |

- **Flat `MPI_Allgatherv` was 8x slower than the desktop alone.** It passes blocks around a ring of 20 ranks in 19 synchronised steps, and the ring crosses Wi-Fi in almost every one of them. The library treats all links as equal.
- **Hierarchical exchange** (gather to one leader per machine, leaders swap machine blocks once, local broadcast) made the exchange 6x faster, without changing a single number in the result.
- It still lost to the desktop alone: half of every step was waiting for Wi-Fi.

### When does the CPU cluster pay off?

Exchange grows with N, computation with N². At 100000 stars:

| Configuration | ms / step |
|---|---|
| desktop, 12 | 1025 |
| both, 20, hierarchical | 987, 1010 |

Break-even at about 100k stars on this Wi-Fi. The laptop gets only 16-17% of the stars, and the exchange costs about as much.

### GPU

| Stars | ms / step | G interactions/s |
|---|---|---|
| 40000 | 12.6 | 127 |
| 100000 | 67.7 | 148 |
| 200000 | 263.6 | 152 |

- 15x the desktop CPU, 35x the laptop. Shared-memory tiling, one thread per star, `rsqrtf`.
- Adding the 11 CPU ranks halved the speed: at most they could add 7%, and the speed calibration gave them too many stars, so the GPU waited.
