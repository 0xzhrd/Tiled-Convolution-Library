# Tiled-Convolution-Library

Header-only CUDA library for 2D convolution (correlation) with arbitrary, user-supplied filter banks. Auditable, dependency-free, and built as one fat binary for Jetson Orin (sm_87), Ada (sm_89) and Hopper (sm_90). Two tiling strategies from PMPP Chapter 7 (halo-cell tiles and cache-based tiles), benchmarked against cuDNN, NPP and OpenCV-CUDA.

<!-- TO FILL: the 4060 and Orin Reflect101 ratio heatmaps side by side, one sentence under each. -->

**Status:** correctness verified on an RTX 4060 Laptop GPU and on a Jetson Orin NX 16 GB, the
deployment target (all six test suites pass, sanitizers clean on both; injected faults detected).
Full benchmark sweeps and Nsight Compute profiles are done on both GPUs: the halo variant is
faster than the cache variant in every cell on both, the reasons are measured, and the selector
always picks halo. Still to do: the deployment power mode and real-footage tests on the Orin.

## Results at a glance

| | RTX 4060 Laptop (WSL2) | Jetson Orin NX 16 GB (MAXN_SUPER) |
|---|---|---|
| Halo, ms per 1080p frame: 3×3 / 7×7 / 15×15 / 31×31 (Clamp, batch 1) | 0.055 / 0.133 / 0.608 / 3.34 | **0.462 / 0.663 / 1.99 / 9.19** |
| Cache faster than halo | 0 of 2160 cells | **0 of 2160 cells** |
| Halo over cache, Reflect101, median | 3.38× | **5.08×** |
| cuDNN time ÷ halo time, median; cuDNN faster | 2.19; 0 cells | **2.50; 0 cells** |
| NPP vs halo at 3×3 and 5×5 (Clamp) | NPP 1.4–1.5× faster | **NPP 2.0–2.2× faster** |
| NPP vs halo from 7×7 up (Clamp) | halo ~2× faster | **halo 1.5–1.9× faster** |
| What limits halo, large filters | shared-load instruction queue (MIO) | constant-cache misses on the coefficients |
| What limits halo, small filters | not profiled | global-load latency in the tile load |

- **No crossover on either GPU:** the cache variant never wins, and loses by more on the Orin.
- **On the Orin, use NPP for 3×3 and 5×5 Clamp filters and halo for everything else.**
- **Register tiling is the next optimisation:** it addresses all three measured halo limits.
- Frame budget with real filters on real footage: to be measured (`tools/filter_demo.cu`).

Details: [`docs/crossover.md`](docs/crossover.md) (4060: sections 3–6; Orin: section 10).

## Purpose

Some image filters belong outside the neural network. Classical, hand-designed filters are still valuable in real-time, safety-critical or resource-constrained systems, for example:

- **Gradient structure tensor:** finds trackable corners, used to estimate camera motion from an image sequence (visual odometry).
- **Multi-scale Laplacian-of-Gaussian (LoG) saliency:** highlights small blob-like targets so the system knows where to look more closely.
- **Blur metric:** measures how sharp a frame is, so blurred frames can be rejected before further processing.
- **Matched filter:** searches for a known target shape, for example to re-acquire a lost track.

These filters need to be **explicit** (you can see exactly what they compute), **auditable** (easy to inspect, verify and debug) and **fast on the hardware that flies**. Established libraries either don't expose arbitrary filter banks efficiently (cuDNN is designed for the multi-channel layers of neural networks, not single-channel image filters) or are closed binaries that can't be inspected. This library is a small, readable alternative, and its benchmark reports honestly where the established libraries are faster.

## How it works

A convolution computes each output pixel as a weighted sum of the input pixels around it. Each weight is one **tap** of the filter; a filter of radius `R` has (2R+1)² taps, from 9 (3×3) to 961 (31×31). On the GPU, each thread block computes one 16×16 tile of output pixels, one pixel per thread. Filter coefficients live in **constant memory**, which broadcasts one value to all 32 threads of a warp in a single read. The two variants differ in where each tile gets its **halo**, the extra `R` pixels on every side that the edge pixels' filter windows reach into:

| | Halo variant (`convl_halo.cuh`, PMPP §7.4) | Cache variant (`convl_cache.cuh`, PMPP §7.5) |
|--|--------------------------------------------|----------------------------------------------|
| Shared memory | Tile **plus** halo, loaded before any arithmetic | Tile only (1 KB) |
| Inner loop | Reads only shared memory | Checks each tap: shared memory if inside the tile, global memory (through the L1 cache) if not |
| Border handling | Once per loaded pixel | Once per halo **tap**, inside the inner loop |

`convl2d()` is the public entry point. It checks the request, confirms the right filter is loaded, and dispatches to the matching compiled kernel. With `Variant::Auto` (the default) it chooses the variant through `SelectorConfig::cache_max_radius`: cache for radii up to that value, halo above. The default is `-1`, meaning always halo, because that is what the 4060 measurements support. The threshold remains configurable in case another GPU measures differently.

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
- **`test_convl2d`**: the selector picks halo at every radius 0–15 by default and still honours a custom threshold; and the runtime dispatcher (the function that picks which compiled kernel to run) produces bit-identical results to calling that kernel directly, including `Auto` routed to the cache kernel through a custom threshold.
- **`test_baselines`**: each established library matches the reference on the cases it supports. It also confirms on the GPU that NPP computes true convolution, so it must be given a flipped filter.

### Verification status

All six suites pass on an **RTX 4060 Laptop GPU** (sm_89, CUDA 12.8, driver 13.2, WSL2). `compute-sanitizer` (memcheck, synccheck, racecheck) reports no errors on `test_correctness`.
All six suites also pass on a **Jetson Orin NX 16 GB** (sm_87, CUDA 12.6, L4T R36.4.7), and `compute-sanitizer` memcheck, racecheck and synccheck report no errors there (on Jetson, run it with `sudo`). Both kernels compile to identical register counts on sm_87 and sm_89.

The tests were also checked by deliberately breaking the code and confirming they fail:

| Injected fault | Detected by |
|----------------|-------------|
| Halo tile load discards its value (`=` changed to `+`) | `test_correctness`: 336 of 689 checks fail, all in the halo variant; cache unaffected |
| `__syncthreads()` moved inside the tile-load loop (divergent barrier) | `compute-sanitizer --tool synccheck`: divergent-barrier errors at R=15 |
| Filter-bank upload offset uses the filter's size instead of the slot size | `test_filter_bank`: all 9 coefficients of slot 2 wrong |

The divergent-barrier fault did not always produce wrong numbers on its own (identity at R=1 still passed), which is why synchronisation is checked with the sanitizer rather than only by comparing results.

## Results (RTX 4060 Laptop, WSL2)

Full analysis: [`docs/crossover.md`](docs/crossover.md). Raw data: [`results/4060.csv`](results/4060.csv) (full sweep), [`results/4060_quick.csv`](results/4060_quick.csv) (quick run), [`results/4060_ncu.md`](results/4060_ncu.md) (profiler table). Heatmaps: [`docs/assets/`](docs/assets/).

### Halo vs cache: no crossover

The textbook expectation was a crossover: the cache variant competitive for small filters, halo winning for large ones. The 4060 shows no crossover: **cache is faster than halo in 0 of the 2160 cells** of the full sweep. On the Reflect101 border at batch 4, **halo is the fastest runner in all 240 cells** (15 filter sizes × 16 image sizes; one of them, 5×5 at 64×64, is an exact tie with cache; NPP has no Reflect101 mode), and halo beats cache by between 1.0× (a tie at 64×64) and 6.0×.

Halo's speed advantage over cache, Reflect101, batch 4, for images of about 640×480 and larger (from `docs/assets/ratio_4060_reflect101_b4.png`):

| Filter | 3×3 | 5×5 | 7×7 | 9×9 – 21×21 | 23×23 | 25×25 – 29×29 | 31×31 |
|--------|-----|-----|-----|-------------|-------|---------------|-------|
| Halo faster by | 1.6–2.1× | ~3.4× | ~2.3× | ~3.3–3.4× | ~3.8× | ~3.5× | ~5.7× |

- **Small images compress the gap.** At 64×64 and 128×128 the launch is only a few dozen blocks across 24 SMs, so both kernels mostly measure fixed launch and scheduling overhead, and the ratio falls towards 1×.
- **From about 640×480 up, the ratio is constant across image size** for each filter size: it reflects a per-pixel cost difference between the kernels, not the image.
- **The ratio is not smooth in filter size** (a dip at 7×7, a bump at 23×23, a jump at 31×31). The profiler explains each.
- **With the Zero border (batch 1), cache never wins either**, and the gap is smaller: at 1920×1080 it rises smoothly from 1.5× at 3×3 to 3.4× at 31×31 (`docs/assets/ratio_4060_zero_b1.png`). The dip, bump and jump appear only with Reflect101.

### Why halo wins (Nsight Compute, 1920×1080, Reflect101, batch 1)

| Radius (filter) | Halo | Cache | Halo faster by | Cache registers | Cache achieved occupancy | Instructions per tap, halo / cache |
|-----------------|------|-------|----------------|-----------------|--------------------------|------------------------------------|
| 2 (5×5) | 131 µs | 461 µs | 3.5× | 29 | 85% | 9.3 / 34.0 |
| 3 (7×7) | 205 µs | 477 µs | 2.3× | 45 | 73% | 6.7 / 15.6 |
| 11 (23×23) | 1.92 ms | 7.31 ms | 3.8× | 93 | 33% | 3.8 / 23.2 |
| 14 (29×29) | 3.03 ms | 10.46 ms | 3.5× | 80 | 49% | 3.6 / 21.2 |
| 15 (31×31) | 3.45 ms | 20.01 ms | 5.8× | 172 | 16% | 3.6 / 23.7 |

Times are at the profiler's fixed base clocks, so they are slower than the benchmark's; the ratios match the heatmap. Instructions per tap are warp instructions ÷ warps ÷ taps. Halo uses 33–36 registers and reaches 90–99% occupancy at every radius.

1. **The cache variant executes about 6× as many instructions per tap.** For large filters, halo needs about 3.6 instructions per tap (a shared-memory load and a fused multiply-add). Cache needs about 21–24: deciding whether the neighbour is in the tile, computing its address, applying the border rule, loading and selecting. Memory is not the problem: cache's L1 hit rate is 75–99%, so the L1 does serve its halo reads, as PMPP §7.5 assumes. The per-tap bookkeeping is what costs. This is also why the border mode matters for cache and not for halo.
2. **Register pressure causes occupancy cliffs.** The compiler gives the cache kernel 93 registers at R=11 and 172 at R=15 (`cuobjdump`, no spills), which allows only 2 and 1 blocks per SM. Measured occupancy falls to 33% and 16%. From R=14 to R=15, cache's work grows 1.28× but its time grows 1.91×: this is the jump at 31×31, and R=11 is the bump at 23×23. On sm_90 the same R=15 kernel compiles to 80 registers, so this is a code-generation effect, not inherent to the algorithm.
3. **The 7×7 "dip" is the cache kernel being unusually slow at 5×5.** At R=2 cache has 62.6% branch efficiency (about 100% at every other radius) and executes more instructions than at R=3, most likely because the compiler kept divergent branches there.
4. **Halo is limited by the shared-memory instruction path.** At R=15 its top stall is MIO throttle (15.3 cycles per issued instruction): the queue that feeds shared-memory load instructions is full. The shared-memory *data* pipe is only at 49.5%, so the limit is the number of shared-load instructions, not the bytes. Bank conflicts are negligible (about 0.6% of shared loads).

Neither kernel is limited by DRAM bandwidth. Halo is limited by the rate of shared-memory load instructions; cache by instruction count and, at R=11 and R=15, by occupancy.

**Decision:** `SelectorConfig::cache_max_radius` defaults to `-1` (always halo). The cache variant remains available through `Variant::Cache`.

### Comparison with cuDNN and NPP

Full sweep, all image sizes and batch sizes (`scripts/margins.py`). Ratios are the library's median time divided by halo's, so above 1 means halo is faster. cuDNN only supports the Zero border here and NPP only Clamp, so each is compared on its own border.

| | Cells | Library faster than halo | Median ratio | Median by filter size |
|---|---|---|---|---|
| cuDNN (Zero) | 720 | **0** | 2.19 | 3×3: 1.35; 5×5–31×31: 2.16–2.57 |
| NPP (Clamp) | 720 | **74** | 1.98 | 3×3: 0.73; 5×5: 0.68; 7×7–31×31: 1.91–1.99 |

- **cuDNN never beats halo** in any of its 720 cells.
- **NPP is the fastest option for 3×3 and 5×5 filters with a Clamp border** on images of 256×256 and larger. Where NPP wins, it leads halo by 1.02–2.39× (median 1.50×). From 7×7 up, halo is about 2× faster than NPP. In a pipeline that needs 3×3 or 5×5 Clamp filters on the 4060, NPP is the faster call.
- At 64×64 and 128×128 several runners come out with identical median times (each kernel runs for only a few microseconds); the CSV records these as ties, not wins.

Example cells from the quick run, 1920×1080, batch 1. Median time per frame in milliseconds, fp32. Lower is better; the fastest runner for each border mode is in **bold**. "—" means that library doesn't support that border mode.

| Filter | Border | Halo | Cache | cuDNN | NPP |
|--------|--------|------|-------|-------|-----|
| 3×3    | zero   | **0.063** | 0.092 | 0.084 | — |
| 3×3    | clamp  | 0.055 | 0.101 | — | **0.025** |
| 3×3    | reflect101 | **0.057** | 0.119 | — | — |
| 7×7    | zero | **0.131** | 0.244 | 0.331 | — |
| 7×7    | clamp | **0.133** | 0.268 | — | 0.242 |
| 15×15  | zero | **0.524** | 1.36 | 1.09 | — |
| 15×15  | clamp | **0.608** | 1.93 | — | 1.05 |
| 31×31  | zero | **3.46** | 9.78 | 5.74 | — |
| 31×31  | clamp | **3.34** | 12.27 | — | 6.84 |
| 31×31  | reflect101 | **3.46** | 19.49 | — | — |

- cuDNN is built for multi-channel network layers; for these single-channel cases its measured algorithm search chose GEMM-based algorithms.
- NPP's lead at 3×3 likely comes from a specialised small-filter path. In the full sweep (`docs/assets/winner_4060_clamp_b1.png`), the only NPP win from 7×7 up is one 7×7 cell at 3200×1800, by 3.3%, which is within noise.
- **Halo costs about the same for every border mode**, because border handling happens once during the tile load, not in the arithmetic.

### Caveats

- WSL2 adds some timing noise (occasional p99 spikes). The cache kernel also runs at two speeds between runs: the same cell (31×31, Zero, 1080p) measured 9.78 ms in the quick run and 11.82 ms in the full sweep, while halo measured 3.46 ms in both. Read cache timings as ±~20%; the conclusion holds at either speed. The 512×512 column of the ratio map is consistently higher than its neighbours and is not yet explained; it may be noise or an effect of the power-of-two row pitch.
- Inputs that fit in the GPU's 24 MB L2 cache stay there between timed runs, so small-image numbers are best-case for every runner; in a live pipeline each frame arrives fresh from memory.
- Filter values and pixel content don't affect timing (every kernel does the same work whatever the values), so the benchmark uses fixed-seed random data.
- The Orin numbers are the ones that count for deployment.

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
- Variant: `Auto` (default; currently always halo), or force `Halo` / `Cache`. To use a threshold, set `opt.selector.cache_max_radius`.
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
- Single-architecture build (faster to compile, e.g. on the Jetson): `-DCMAKE_CUDA_ARCHITECTURES=87`.
- Docker (`docker/Dockerfile`) and CI (`.github/workflows/ci.yml`) are written but **not yet tested**.
- Jetson Orin: build natively with JetPack's CUDA and cuDNN. Before benchmarking, run `sudo nvpmodel -m 0` and `sudo jetson_clocks`, and record the power mode with `--label`.

### Profiling a single cell

`bench` accepts subset flags (`--runners`, `--radii`, `--borders`, `--sizes`, `--batches`, comma-separated), so one kernel can be timed or profiled without running the whole grid. A subset CSV is marked as such in its header.

```bash
ncu --set full --kernel-name-base demangled --launch-count 1 --kill yes \
    --kernel-name regex:"convl_cache_kernel<\(int\)15, tiled_convolution::BorderReflect101" \
    -o profiles/cache_r15_reflect101 \
    ./build/bench --benchmark --runners cache --radii 15 --borders reflect101 \
                  --sizes 1920x1080 --batches 1 --warmup 1 --iters 1 --out /tmp/x.csv
python3 scripts/ncu_table.py      # one table from every report in profiles/
```

On WSL2, profiling needs GPU performance counters enabled for all users on the Windows side (NVIDIA App: System › Advanced › Developer), followed by a Windows restart.

## Hardware targets

`CMAKE_CUDA_ARCHITECTURES` defaults to `87;89;90`: one binary for the Orin NX (deployment), the RTX 4060 (development) and Hopper (cloud validation). The code uses no architecture-specific features, so the deployable path runs unchanged on all three.

## Benchmark notes

- **Grid:** all 15 odd filter sizes from 3×3 to 31×31, 16 input sizes up to 3840×2160, batch sizes 1, 4 and 8, three border modes: 2160 cells, 8640 CSV rows. (The specification's "64 random kernel sizes" can't mean 64 distinct sizes, since only 15 odd sizes exist in that range. Filter values don't affect timing, so each size uses one fixed-seed random filter.)
- **Batch:** the number of images processed in one kernel launch (the grid's z dimension, at most 65,535). Batching amortises launch overhead and fills the GPU when single images are small.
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
scripts/              plot_heatmap.py, ncu_table.py, margins.py
docs/                 crossover.md, figures in docs/assets/
results/              committed benchmark CSVs and the profiler table
docker/               reproducible build
```

## Roadmap

- Jetson Orin NX: the deployment power mode (25 W, 15 W) and real-footage frame budget (`filter_demo`).
- Halo register tiling: each thread computes 2–4 adjacent outputs, cutting shared-load instructions and constant-coefficient reads per multiply-add, with wider tiles for a fuller tile load (the measured limits on both GPUs).
- Cache variant: `__launch_bounds__` to separate the occupancy cost from the instruction cost, and an interior/edge split so interior blocks skip per-tap border checks.
- Region-of-interest windows (compute a search box, not the whole frame).
- Multi-filter launches: load a tile once, apply N filters (structure tensor, LoG scales).
- Separable fast path for Gaussian, Scharr and box filters.
- Hopper TMA + warp-specialised variant (sm_90 only, kept out of the deployable build).

## Licence

