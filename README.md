# Tiled-Convolution-Library

Header-only CUDA library for 2D convolution (correlation) with arbitrary, user-supplied filter banks. Auditable, dependency-free, and built as one fat binary for Jetson Orin (sm_87), Ada (sm_89) and Hopper (sm_90). Two tiling strategies from PMPP Chapter 7 (halo-cell tiles and cache-based tiles), benchmarked against cuDNN, NPP and OpenCV-CUDA.

<!-- TO FILL after the full sweep: the Orin heatmap, then one sentence reading it. -->

**Status:** correctness verified on an RTX 4060 Laptop GPU (all six test suites pass, sanitizers
clean, injected faults detected). A quick benchmark has been run on the 4060 (results below).
The full sweep and the Jetson Orin run are still to do.

## Purpose

Some image filters belong outside the neural network. Classical, hand-designed filters are still valuable in real-time, safety-critical or resource-constrained systems, for example:

- **Gradient structure tensor:** finds trackable corners, used to estimate camera motion from an image sequence (visual odometry).
- **Multi-scale Laplacian-of-Gaussian (LoG) saliency:** highlights small blob-like targets so the system knows where to look more closely.
- **Blur metric:** measures how sharp a frame is, so blurred frames can be rejected before further processing.
- **Matched filter:** searches for a known target shape, for example to re-acquire a lost track.

These filters need to be **explicit** (you can see exactly what they compute), **auditable** (easy to inspect, verify and debug) and **fast on the hardware that flies**. Established libraries either don't expose arbitrary filter banks efficiently (cuDNN is designed for the multi-channel layers of neural networks, not single-channel image filters) or are closed binaries that can't be inspected. This library is a small, readable alternative, and its benchmark reports honestly where the established libraries are faster.

## How it works

A convolution computes each output pixel as a weighted sum of the input pixels around it. On the GPU, each thread block computes one 16×16 tile of output pixels, one pixel per thread. Filter coefficients live in **constant memory**, which broadcasts one value to all 32 threads of a warp in a single read. The two variants differ in where each tile gets its **halo**, the extra `R` pixels on every side that the edge pixels' filter windows reach into:

| | Halo variant (`convl_halo.cuh`, PMPP §7.4) | Cache variant (`convl_cache.cuh`, PMPP §7.5) |
| |--------------------------------------------|----------------------------------------------|
| Shared memory | Tile **plus** halo, loaded before any arithmetic | Tile only (1 KB)         |
| Inner loop | Reads only shared memory | Checks each tap: shared memory if inside the tile, global memory (through the L1 cache) if not |
| Border handling | Once per loaded pixel | Once per halo **tap**, inside the inner loop      |

`convl2d()` is the public entry point. It checks the request, confirms the right filter is loaded, and dispatches to the matching compiled kernel.

## Correctness

Every result is checked, not assumed. A host reference (`reference.hpp`) computes the correlation in double precision. GPU results must match it to within a per-pixel tolerance derived from floating-point rounding theory (Higham's γₙ bound scaled by Σ|f|·|x|), which never fails a correct kernel but still catches a single wrong filter tap. NaN always counts as a failure.

- **`test_boundary`, `test_reference`** (CPU only): border-handling policies, and the reference itself, against hand-computed answers (identity, shift direction, borders, filter flip, the comparison function).
- **`test_filter_bank`**: filter coefficients reach the GPU exactly as uploaded, and filter slots don't overwrite each other.
- **`test_correctness`**: the main suite. Both variants against the reference for:
  1. filter radii 1–15 (including 9, the first radius where PMPP's textbook block layout can't launch);
  2. all three border modes;
  3. two tile shapes;
  4. fp32 and uint8 input;
  5. odd image sizes (partial tiles);
  6. pitched (row-padded) batches;
  7. poisoned outputs, so any pixel a kernel fails to write shows up as NaN;
  8. known answers: identity, correlation convention, and run-to-run determinism.
- **`test_convl2d`**: the runtime dispatcher (the function that picks which compiled kernel to run) produces bit-identical results to calling that kernel directly.
- **`test_baselines`**: each established library matches the reference on the cases it supports. It also confirms on the GPU that NPP computes true convolution, so it must be given a flipped filter.

### Verification status

All six suites pass on an **RTX 4060 Laptop GPU** (sm_89, CUDA 12.8, driver 13.2, WSL2).`compute-sanitizer` (memcheck, synccheck, racecheck) reports no errors on `test_correctness`.
**Jetson Orin: not yet run.**

The tests were also checked by deliberately breaking the code and confirming they fail:

| Injected fault | Detected by |
|----------------|-------------|
| Halo tile load discards its value (`=` changed to `+`) | `test_correctness`: 336 of 689 checks fail, all in the halo variant; cache unaffected |
| `__syncthreads()` moved inside the tile-load loop (divergent barrier) | `compute-sanitizer --tool synccheck`: divergent-barrier errors at R=15 |
| Filter-bank upload offset uses the filter's size instead of the slot size | `test_filter_bank`: all 9 coefficients of slot 2 wrong             |

The divergent-barrier fault did not always produce wrong numbers on its own (identity at R=1 still passed), which is why synchronisation is checked with the sanitizer rather than only by comparing results.

## Results so far (quick benchmark, RTX 4060 Laptop, WSL2)

**Preliminary.** These come from `bench --quick`: 3 image sizes, 4 radii, batch 1. They show the trend; the full sweep (15 radii × 16 sizes × 3 batch sizes) is still to run.
Raw data: [`results/4060_quick.csv`](results/4060_quick.csv).

Median time per frame in milliseconds, 1920×1080, fp32, batch 1. Lower is better; the fastest runner for each border mode is in **bold**. "—" means that library doesn't support that border mode.

| Filter | Border | Halo | Cache | cuDNN | NPP |
|--------|--------|------|-------|-------|-----|
| 3×3    | zero   |**0.063** | 0.092 |0.084| —   |
| 3×3    | clamp  | 0.055 | 0.101 | — | **0.025** |
| 3×3    | reflect101 | **0.057** | 0.119 | — | — |
| 7×7    | zero | **0.131** | 0.244 | 0.331 | — |
| 7×7    | clamp | **0.133** | 0.268 | — | 0.242 |
| 15×15  | zero | **0.524** | 1.36 | 1.09 | — |
| 15×15  | clamp | **0.608** | 1.93 | — | 1.05 |
| 31×31  | zero | **3.46** | 9.78 | 5.74 | — |
| 31×31  | clamp | **3.34** | 12.27 | — | 6.84 |
| 31×31  | reflect101 | **3.46** | 19.49 | — | — |

What the quick run shows:

1. **The halo variant beat the cache variant in all 36 cells**, by 1.1× (3×3, 256×256) up to 5.9× (31×31, Reflect101, 720p). That contradicts the expectation that the cache variant would win for small filters. The selector's default threshold (`cache_max_radius = 3`) was a placeholder and is wrong for this GPU; it should be set from the full sweep, which so far suggests "always halo" on the 4060.
2. **The cache variant gets much slower as the filter grows, and slower still with border handling** At 31×31 it is 2.8× slower than halo with Zero borders and 5.6× slower with Reflect101. This matches the design: the cache variant applies the border policy on every halo tap inside its inner loop, while the halo variant pays it once per loaded pixel. The compiler also reports 172 registers per thread for the cache kernel at R=15, versus about 33 for halo, which limits how many blocks fit on each SM. Profiler readings to confirm which effect dominates are still to be taken.
3. **Halo is faster than cuDNN for every Zero-border cell measured**, by 1.3× at 3×3 to 1.7× at 31×31 (1080p). cuDNN is built for multi-channel network layers, and it chose GEMM-based algorithms (algorithm IDs 1 and 2) for these single-channel cases.
4. **NPP wins at 3×3**, about 2.2× faster than halo at 720p and 1080p, likely through a specialised small-filter path. From 7×7 upwards, halo is 1.8–2× faster than NPP.
5. **The halo variant costs about the same for every border mode**, because border handling happens once during the tile load, not in the arithmetic.

Caveats: the numbers are from WSL2, which adds some timing noise (occasional p99 spikes). Inputs stay in the GPU's L2 cache between timed runs, so small-image numbers are best-case; in a live pipeline each frame arrives fresh from memory. The Orin numbers are the ones that count for deployment.

## Usage

```cpp
#include "t_convl/convl2d.cuh"
#include "t_convl/device_buffer.hpp"   // optional RAII helpers for buffers, streams, events
using namespace tiled_convolution;

FilterBank bank;                                      // tracks what is in the constant-memory bank
bank.upload(0, Filter("sobel_x", 1, {-1,0,1, -2,0,2, -1,0,1}), stream);

ConvOptions opt;                                      // defaults: Reflect101 border, Auto variant
Variant ran = convl2d(bank, /*slot*/ 0, /*radius*/ 1,
                      in_view, out_view, stream, opt); // asynchronous; returns the variant used
```

- The caller owns all memory; the library owns only the computation.
- Input: `Image<const T>` for `float` or `uint8_t` (for example an NV12 Y plane), with any row pitch. Output: `Image<float>`.
- Convention: **correlation** (no filter flip), like OpenCV's `filter2D`. Filters are stored row-major; tap (dx, dy) is at index `(dy+r)*(2r+1) + (dx+r)`. Radius 0–15 (1×1 to 31×31).
- Border modes: Zero, Clamp (repeat the edge pixel), Reflect101 (mirror without repeating the edge pixel).
- The `.cu` file that uploads a filter must be the one that launches the kernels reading it. Without `-rdc`, each `.cu` file gets its own copy of the constant-memory bank.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # add -DCUDNN_ROOT=... if needed
cmake --build build
ctest --test-dir build --output-on-failure                # GPU tests report "skipped" without a GPU
./build/bench --plan                                      # print the grid, no GPU needed
./build/bench --benchmark --quick --label 4060-wsl2 --out results/4060_quick.csv
./build/bench --benchmark --label 4060-wsl2 --out results/4060.csv
python3 scripts/plot_heatmap.py results/4060.csv --out docs/assets
```

- The **library** needs only CUDA. cuDNN and NPP are needed only to build the benchmark and `test_baselines`. OpenCV with CUDA modules is optional (`-DT_CONVL_WITH_OPENCV=ON`) and has **not yet been built or validated** in this repository.
- CPU-only build (no GPU tests): `-DT_CONVL_BUILD_CUDA=OFF`.
- Docker (`docker/Dockerfile`) and CI (`.github/workflows/ci.yml`) are written but **not yet tested**.
- Jetson Orin: build natively with JetPack's CUDA and cuDNN. Before benchmarking, run `sudo nvpmodel -m 0` and `sudo jetson_clocks`, and record the power mode with `--label`.

## Hardware targets

`CMAKE_CUDA_ARCHITECTURES` defaults to `87;89;90`: one binary for the Orin NX (deployment), the RTX 4060 (development) and Hopper (cloud validation). The code uses no architecture-specific features, so the deployable path runs unchanged on all three.

## Benchmark notes

- **Grid:** all 15 odd filter sizes from 3×3 to 31×31, 16 input sizes up to 3840×2160, batch sizes 1, 4 and 8, three border modes. (The specification's "64 random kernel sizes" can't mean 64 distinct sizes, since only 15 odd sizes exist in that range. Filter values don't affect timing, so each size uses one fixed-seed random filter.)
- **Timing:** CUDA events around each call (GPU time, not host time), 5 warm-up runs and 50 timed runs per cell. A short spin kernel before each timed run keeps host launch latency out of the measurement. Median and 99th percentile are reported.
- **cuDNN:** `cudnnConvolutionForward`, cross-correlation, FP32 FMA math (TF32 tensor cores disabled for a like-for-like comparison), algorithm chosen by measurement with `cudnnFindConvolutionForwardAlgorithm`. cuDNN 9 marks this API deprecated; it still works, and the current interface is the graph API. Zero border only.
- **NPP:** `nppiFilterBorder_32f_C1R_Ctx`. NPP's header documents coefficients "stored in reverse order" (true convolution), so the wrapper uploads the flipped filter. Replicate (Clamp) border only. No batching, so one call per image is part of its measured cost.
- **OpenCV-CUDA:** `cv::cuda::createLinearFilter`. Anything the installed version rejects is recorded as `unsupported` in the CSV rather than assumed.
- **Every runner gets a row in every cell:** `ok`, `unsupported`, `skipped` (outside the border contract) or `error`, with the reason.

## Repository layout

```
include/t_convl/      the library (headers only)
tests/                host and GPU tests
benchmarks/           bench.cu and the baseline wrappers
scripts/              plot_heatmap.py
docs/                 crossover.md, figures in docs/assets/
results/              committed benchmark CSVs
docker/               reproducible build
```

## Roadmap

- Full benchmark sweep on the 4060 and on the Jetson Orin; set the selector threshold per device.
- Profile both variants (Nsight Compute) to explain the halo/cache gap.
- Region-of-interest windows (compute a search box, not the whole frame).
- Multi-filter launches: load a tile once, apply N filters (structure tensor, LoG scales).
- Separable fast path for Gaussian, Scharr and box filters.
- Hopper TMA + warp-specialised variant (sm_90 only, kept out of the deployable build).

## Licence

MIT. See [LICENSE](LICENSE).