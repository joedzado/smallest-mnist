# smallest-mnist

Drop-in, zero-dependency C++ headers that run the world's smallest MNIST digit classifiers (88 B & 126 B) up to **297x faster** and **11.5x smaller in RAM** — from Apple Silicon to Raspberry Pi and ESP32.

![Before vs After performance: 297x faster, 11.5x less RAM, 3.8x smaller binary](docs/perf.svg)

## Use It (1 Header, 1 Function)

Copy either header into your project — no `libm`, no `libc++`, no heap, no OS required:

- [`include/sandergi88.hpp`](include/sandergi88.hpp) — **95.23%** accuracy · **297x faster** on 11 cores (53x on 1 core) · ~5 KB flash · 0 B static RAM
- [`include/sandergi126.hpp`](include/sandergi126.hpp) — **97.21%** accuracy · **158x faster** on 11 cores (25x on 1 core) · ~7 KB flash · 0 B static RAM

```cpp
#include "sandergi88.hpp"

int digit = mnist::s88::predict(img_28x28_u8); // returns 0..9
```

Runs ARM64 NEON/FP16 automatically on Apple Silicon / Raspberry Pi 5, and falls back to portable scalar C++ on Raspberry Pi 3/4, ESP32, Cortex-M, RISC-V, and x86 (define `MNIST_FORCE_SCALAR` to force scalar).

## Verify & Benchmark

```sh
git clone https://github.com/joedzado/smallest-mnist.git && cd smallest-mnist
make data   # download official 10,000-image MNIST test set
make test   # verify 100% bit-exact parity (NEON + scalar) & model checksums
make bench  # run local speed benchmark
```

## Models & Credits

All weights are stock from the original Jelly entries (unchanged, verified bit-for-bit against the 10,000-image MNIST test set):

| Rank | Author | Size | Accuracy | Before → After (10k, M3 Pro) | Header / Source |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | **SanderGi** | **88 B** | 95.23% | 94.0 → **0.317 ms (297x)** | [`include/sandergi88.hpp`](include/sandergi88.hpp) · [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) |
| 2 | **ke_vgeniy** | 96 B | 95.13% | 67.0 → **0.81 ms (83x)** | [`top5/replicate.cpp`](top5/replicate.cpp) · [x.com/ke_vgeniy](https://x.com/ke_vgeniy/status/2137479075799208140) |
| 3 | **SanderGi** | 126 B | **97.21%** | 86.0 → **0.543 ms (158x)** | [`include/sandergi126.hpp`](include/sandergi126.hpp) · [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) |
| 4 | **SolsticeEm73365** | 128 B | 97.18% | 86.0 → **1.27 ms (68x)** | [`top5/replicate.cpp`](top5/replicate.cpp) · [x.com/SolsticeEm73365](https://x.com/SolsticeEm73365/status/2137422133123063925) |
| 5 | **_Wolfino** | 128 B | 96.66% | 81.0 → **1.40 ms (58x)** | [`top5/replicate.cpp`](top5/replicate.cpp) · [x.com/_Wolfino](https://x.com/_Wolfino/status/2137360517400588661) |

Leaderboard reference: [paperpaper886/mnist-byte-golf-bench](https://github.com/paperpaper886/mnist-byte-golf-bench).
