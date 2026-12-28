# smallest-mnist

Ultra-fast, minimal-RAM C++23 / ARM64 NEON runners for the **Top 5 smallest MNIST digit classifiers** (≥95% test accuracy, code + embedded weights in 88–128 bytes of Jelly), with exact 50,000/50,000 bit-for-bit prediction parity.

> **Headline (`#1 SanderGi 88B` on Apple M3 Pro, 10,000 MNIST test images):**
> **297x faster** (**52.8x** single-threaded) · **11.5x less RAM** · **3.8x smaller binary** · **31.6M images/sec** · **10,000/10,000 exact match**

![Speedup progression for #1 SanderGi 88B](docs/perf-progression.svg)

![Memory footprint and binary size comparison](docs/perf-ram-space.svg)

![Top 5 smallest MNIST classifiers speedup comparison](docs/perf-top5.svg)

## Performance & Memory (`#1 SanderGi 88B`)

Measured on Apple M3 Pro (11 cores: 5P + 6E) over all 10,000 MNIST test images, comparing the original baseline C++ replication (`replicate.cpp`, `double` + `std::vector`) against the tuned ARM64 NEON runner ([`top5/s88.cpp`](top5/s88.cpp)):

| Metric | Baseline | Optimized (`top5/s88`) | Improvement |
| --- | ---: | ---: | ---: |
| **Speed (11 threads)** | 94.0 ms | **0.317 ms** (`31.7 ns/img`) | **297x faster** (31.6M img/s) |
| **Speed (1 thread)** | 94.0 ms | **1.78 ms** (`178 ns/img`) | **52.8x faster** (5.62M img/s) |
| **Peak RAM** (`phys_footprint`) | 16.56 MiB | **1.38 MiB** *(macOS floor: 1.14 MiB)* | **11.5x smaller** |
| **Binary size** (stripped) | 130 KB | **34 KB** *(1-page Mach-O, `libSystem` only)* | **3.8x smaller** |
| **Model size** | 88 B | **88 B** *(stock weights)* | exact 10,000/10,000 match |

### Top 5 Optimized Runners

| Rank | Author | Bytes | Accuracy (10k) | `top5/replicate` (11T) | `top5/fast` / `top5/s88` (11T) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **SanderGi** | **88 B** | 9,523 (95.23%) | 0.96 ms (**98x**) | **0.317 ms (297x)** |
| 2 | **ke_vgeniy** | 96 B | 9,513 (95.13%) | 0.81 ms (**83x**) | — |
| 3 | **SanderGi** | 126 B | **9,721 (97.21%)** | 1.26 ms (**68x**) | **0.548 ms (157x)** |
| 4 | **SolsticeEm73365** | 128 B | 9,718 (97.18%) | 1.27 ms (**68x**) | — |
| 5 | **_Wolfino** | 128 B | 9,666 (96.66%) | 1.40 ms (**58x**) | — |

## Embed / Microcontroller Usage

[`include/sandergi88.hpp`](include/sandergi88.hpp) (95.23%) and [`include/sandergi126.hpp`](include/sandergi126.hpp) (97.21%) are standalone freestanding single-header libraries with pre-baked `constexpr` weights and sine basis tables — zero heap, zero OS/POSIX, zero `libm`, zero `libc++`, 0 bytes static RAM (`__DATA`), and ~5 KB flash (`#1`) / ~12 KB combined (`#1` + `#3`).

```cpp
#include "include/sandergi88.hpp"

int classify(const uint8_t img_28x28[784]) {
    return mnist::s88::predict(img_28x28); // returns 0..9
}
```

ARM64 NEON + FP16 is selected automatically when available; Cortex-M, ESP32, RISC-V, and x86 fall back to the portable scalar path (define `MNIST_FORCE_SCALAR` to force scalar). [`top5/s88.cpp`](top5/s88.cpp) and [`top5/fast.cpp`](top5/fast.cpp) are thin CLI/benchmark wrappers around these headers.

## Quick Start

```sh
git clone https://github.com/joedzado/smallest-mnist.git
cd smallest-mnist

# 1. Download official MNIST test split (10,000 images)
make data

# 2. Build & verify 10,000/10,000 exact parity + SHA-256 checksums
make test

# 3. Run benchmarks
make bench
```

> Requires ARM64 macOS (Apple Silicon) for `top5/s88` and `top5/fast` (`<arm_neon.h>` + FP16). `top5/replicate.cpp` is portable C++23 (`ftlc` or `clang++`).

## How the Optimizations Work

All five Jelly models extract 2D gradient-product maps (`gx*gx`, `gx*gy`, `gy*gy`) from each 28×28 `uint8` image (models #3–#5 first de-slant rows via second-moment skew shifts), project onto low-frequency sine bases (`sin((i+1)*(j+1)/div)`), and score 10 classes via chaotic trig weights `sin(double(v^k))` (`__uint128_t` preserves exact IEEE-754 rounding).

Key runner optimizations (stock weights, zero accuracy drift):

- **Zero heap allocations**: eliminated ~156 `std::vector` allocations per image; fused gradient + bilinear projection in registers.
- **Active-weight basis pruning**: `#1` only uses 47 of 75 projected features (pruning 1 of 5 basis rows and unused `j1=3` lanes); `#3` uses 70 of 108 (pruning 2 of 6 basis rows).
- **8-column-strip FP16 NEON `j`-reduction** (`top5/s88.cpp`): scales integer gradients by `2^-10` (`vcvtq_n_f16_s16`), accumulates 8 columns × 5 basis rows in `float16x8_t` with a 1-load/row 2x-unrolled sliding register window, and widens to FP32 via `vfmlalq_low/high_f16` — cutting horizontal reductions by 10x.
- **Branchless 2D bounding box + masked tail strip**: top/bottom row scan + branchless NEON `vorrq_u8` column bounds skip blank MNIST margins; columns `18..25` run as a masked 8-wide FP16 strip (zero scalar tail loop).
- **Direct register scoring**: weights reordered at startup to match register layout with 3-way parallel FMA accumulators (breaks 47-deep latency chains).
- **Zero-copy `mmap` + minimal RAM**: dropped `<iostream>`/`<fstream>`/`libc++.1.dylib` (`-nostdlib++`, links only `libSystem.B.dylib`), 16 KB worker stacks, and 64-image dynamic work stealing across all cores.

## Top 5 Leaderboard & Checksums

| Rank | Author | Bytes | Language | Test (10k) | SHA-256 (`.jelly`) | File | Source |
| ---: | --- | ---: | --- | ---: | --- | --- | --- |
| 1 | SanderGi | 88 | Jelly | 9,523 (95.23%) | `84a186842ebd751f1e9c57d3f53bc436742c74545e9dc1826cb337e707f71145` | [`top5/01_sandergi_88b.jelly`](top5/01_sandergi_88b.jelly) | [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) |
| 2 | ke_vgeniy | 96 | Jelly | 9,513 (95.13%) | `e1d593c3e7e9435b7e9160105327a113d70994bfa45dfc28966bbe83bdd53f52` | [`top5/02_ke_vgeniy_96b.jelly`](top5/02_ke_vgeniy_96b.jelly) | [x.com/ke_vgeniy](https://x.com/ke_vgeniy/status/2137479075799208140) |
| 3 | SanderGi | 126 | Jelly | 9,721 (97.21%) | `31939e7269fbed639f81e28f91bda1c1219cf126691c754c1701577dd55c251c` | [`top5/03_sandergi_126b.jelly`](top5/03_sandergi_126b.jelly) | [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) |
| 4 | SolsticeEm73365 | 128 | Jelly | 9,718 (97.18%) | `d0beac9bb7e5b55bddfbac1e178e71bd81019327d79f036f17feece6f453d183` | [`top5/04_solstice_128b.jelly`](top5/04_solstice_128b.jelly) | [x.com/SolsticeEm73365](https://x.com/SolsticeEm73365/status/2137422133123063925) |
| 5 | _Wolfino | 128 | Jelly | 9,666 (96.66%) | `619e278345910894f23027f1efe8d1ae3ab550c4775b87d9bdc3e83dd85d6cb6` | [`top5/05_wolfino_128b.jelly`](top5/05_wolfino_128b.jelly) | [x.com/_Wolfino](https://x.com/_Wolfino/status/2137360517400588661) |

Other notable milestones tracked on [paperpaper886/mnist-byte-golf-bench](https://github.com/paperpaper886/mnist-byte-golf-bench):
- **ajanraj25** (143 B, PyLab, 95.31%) — smallest Python/PyLab entry
- **Miles Cranmer** (154 B, NumPy, 95.11%) — original viral tweet ([status/2137236204248764563](https://x.com/MilesCranmer/status/2137236204248764563))
- **Philleo-993** (993 B, PyTorch gzipped, 99.25%) — smallest >99% classifier ([jphilleo/mnist-golf-1000](https://github.com/jphilleo/mnist-golf-1000))
