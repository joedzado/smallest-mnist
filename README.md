# smallest-mnist

Top 5 smallest MNIST digit classifiers (≥95% test accuracy, code + embedded weights) from the Dec 2026 MNIST byte-golf wave, downloaded with exact Jelly code-page bytes and replicated in C++23.

## Top 5 Leaderboard (as of 2026-12-28)

| Rank | Author | Bytes | Language | Test (10,000) | SHA-256 (`.jelly`) | File | Source |
| ---: | --- | ---: | --- | ---: | --- | --- | --- |
| 1 | SanderGi | 88 | Jelly | 9,523 (95.23%) | `84a186842ebd751f1e9c57d3f53bc436742c74545e9dc1826cb337e707f71145` | `top5/01_sandergi_88b.jelly` | [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) / [bench#1](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/1) |
| 2 | ke_vgeniy | 96 | Jelly | 9,513 (95.13%) | `e1d593c3e7e9435b7e9160105327a113d70994bfa45dfc28966bbe83bdd53f52` | `top5/02_ke_vgeniy_96b.jelly` | [x.com/ke_vgeniy/status/2137479075799208140](https://x.com/ke_vgeniy/status/2137479075799208140) |
| 3 | SanderGi | 126 | Jelly | 9,721 (97.21%) | `31939e7269fbed639f81e28f91bda1c1219cf126691c754c1701577dd55c251c` | `top5/03_sandergi_126b.jelly` | [SanderGi/MNIST-Golf](https://github.com/SanderGi/MNIST-Golf) / [bench#2](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/2) |
| 4 | SolsticeEm73365 | 128 | Jelly | 9,718 (97.18%) | `d0beac9bb7e5b55bddfbac1e178e71bd81019327d79f036f17feece6f453d183` | `top5/04_solstice_128b.jelly` | [x.com/SolsticeEm73365/status/2137422133123063925](https://x.com/SolsticeEm73365/status/2137422133123063925) |
| 5 | _Wolfino | 128 | Jelly | 9,666 (96.66%) | `619e278345910894f23027f1efe8d1ae3ab550c4775b87d9bdc3e83dd85d6cb6` | `top5/05_wolfino_128b.jelly` | [x.com/_Wolfino/status/2137360517400588661](https://x.com/_Wolfino/status/2137360517400588661) |

Other notable milestones tracked on [paperpaper886/mnist-byte-golf-bench](https://github.com/paperpaper886/mnist-byte-golf-bench):
- **ajanraj25** (143B, PyLab, 95.31%) — smallest Python/PyLab entry
- **Miles Cranmer** (154B, NumPy, 95.11%) — original viral tweet ([status/2137236204248764563](https://x.com/MilesCranmer/status/2137236204248764563))
- **Philleo-993** (993B, PyTorch gzipped, 99.25%) — smallest >99% classifier ([jphilleo/mnist-golf-1000](https://github.com/jphilleo/mnist-golf-1000))

## Reproduce on Any Machine

1. Clone this repo:
   ```sh
   git clone ssh://git@git.dzado.net:2222/joedzado/smallest-mnist.git
   cd smallest-mnist
   ```

2. Download and decompress the official MNIST test split:
   ```sh
   mkdir -p mnist-data
   curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz -o mnist-data/t10k-images-idx3-ubyte.gz
   curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz -o mnist-data/t10k-labels-idx1-ubyte.gz
   gunzip -kf mnist-data/t10k-images-idx3-ubyte.gz mnist-data/t10k-labels-idx1-ubyte.gz
   ```

3. Build and run the C++ replication (uses `ftlc` or `clang++ -std=c++20 -O3`):
   ```sh
   ftlc -O3 -o top5/replicate top5/replicate.cpp
   ./top5/replicate
   shasum -a 256 top5/*.jelly
   ```

## How They Work

All five Jelly models extract 2D gradient-product maps (`gx*gx`, `gx*gy`, `gy*gy`) from the 28×28 uint8 image (models #3–#5 first de-slant rows via second-moment skew shifts), project onto low-frequency sine bases (`sin((i+1)*(j+1)/div)`), and score 10 classes via chaotic trig weights generated from each raw weight byte `v` as `sin(double(v^k))` for `k = 1..10` (`__uint128_t` preserves exact IEEE-754 rounding matching Python/Jelly `float(v ** k)`).

## Live Jelly Interpreter Check (Optional)

To run the raw `.jelly` files directly in Dennis Mitchell's Jelly interpreter:
```sh
git clone https://github.com/DennisMitchell/jellylanguage.git
git -C jellylanguage checkout 70c9fd93ab009c05dc396f8cc091f72b212fb188
```
