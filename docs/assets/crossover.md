# Halo vs cache: is there a crossover on the RTX 4060 Laptop GPU?

Status: 4060 (sm_89, 24 SMs, WSL2) complete. Orin NX (sm_87) pending, Phase 3.

## 1. Question

The library has two tiled variants of 2D correlation (PMPP Ch. 7):

- **halo** (§7.4): each block loads its 16×16 output tile *plus* an R-pixel border into shared
  memory, then computes every tap from shared memory.
- **cache** (§7.5): each block loads only the 16×16 tile into shared memory; taps that fall
  outside it are read from global memory, relying on L1 to serve them.

The textbook expectation is a crossover: cache competitive at small radius (little halo to
load), halo winning at large radius. The selector (`SelectorConfig::cache_max_radius`) was set
to 3 as a placeholder until measured.

## 2. Method

- Grid: 15 radii (3×3..31×31) × 16 input sizes (64×64..3840×2160) × batch {1, 4, 8} ×
  border {zero, clamp, reflect101}; runners halo, cache, cuDNN, NPP. 2160 cells.
- Timing: CUDA events around the convolution only; 5 warm-up + 50 timed runs per cell; a spin
  kernel before each timed run hides host launch latency; median reported, p99 recorded.
- Data: `results/4060.csv`. Heatmaps: `docs/assets/winner_4060_*.png`, `ratio_4060_*.png`.
- Profiling: Nsight Compute, `--set full`, both variants at R = 2, 3, 11, 14, 15, reflect101,
  1920×1080, batch 1, one kernel per run via bench's subset flags. Reports in `profiles/`
  (not committed). Register counts from `cuobjdump --dump-resource-usage`.

## 3. Result: no crossover

On reflect101, batch 4, cache never wins a cell. The halo/cache time ratio ranges from 1.0×
(a tie at 64×64, where both are dominated by launch overhead) to 6.0×. From about 640×480
upward the ratio is constant across image size for each filter size, so it reflects a
per-pixel cost difference between the kernels rather than anything about the image.

Ratio by filter size at the large-image plateau (from `ratio_4060_reflect101_b4.png`):

| Filter | 3×3 | 5×5 | 7×7 | 9×9–21×21 | 23×23 | 25×25–29×29 | 31×31 |
|---|---|---|---|---|---|---|---|
| halo ÷ cache speed | ~1.6–2.1 | ~3.4 | ~2.3 | ~3.3–3.4 | ~3.8 | ~3.5 | ~5.7 |

The ratio does not grow smoothly with radius: there is a dip at 7×7, a bump at 23×23 and a jump
at 31×31. Sections 4–5 explain each.

### 3.1 Zero border, batch 1 (`ratio_4060_zero_b1.png`)

Cache never wins here either, at the border that is cheapest for it. The smallest ratio is 1.0×
(3×3 at 128×128). At 1920×1080:

| Filter | 3×3 | 5×5 | 7×7 | 9×9 | 11×11 | 13×13 | 15×15 | 17×17 | 19×19 | 21×21 | 23×23 | 25×25–31×31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zero, b1 | 1.5 | 1.9 | 1.9 | 1.9 | 2.0 | 1.9 | 2.2 | 2.5 | 2.8 | 3.0 | 3.2 | 3.4 |

- The gap is smaller than with reflect101 at every filter size (31×31: 3.4× vs ~5.7×), consistent
  with cache paying the border rule inside its per-tap path (section 6.1).
- The ratio rises smoothly with filter size. The dip at 7×7, the bump at 23×23 and the jump at
  31×31 appear only with reflect101, so they belong to the reflect101 instantiations of the cache
  kernel.
  <!-- TODO: check with cuobjdump whether the BorderZero cache kernels avoid the 93/172-register
       counts at R=11 and R=15 (section 4 lists reflect101 only). -->
- Two isolated cells stand out from their neighbours: 3×3 at 2560×1440 (2.0×) and 11×11 at
  1024×1024 (1.4×). Probably timing noise. <!-- TODO: compare their p99 with their median. -->
- The quick run measured 2.8× for 31×31, zero, 1920×1080, batch 1; the full sweep shows 3.4× for
  the same cell. Halo's median is identical in both runs (3.458 vs 3.459 ms); cache moved from
  9.78 ms to 11.82 ms. The quick run's cache p99 was already 11.67 ms, so cache was switching
  between two speeds during that run, and the sweep measured the slower one throughout. The cause
  is unconfirmed (a clock or power state of the laptop GPU under WSL2 is plausible). Cache's
  timings should be read as ±~20% between runs; halo's are stable.

### 3.2 Clamp border, batch 1: fastest runner (`winner_4060_clamp_b1.png`)

Cache is never the fastest runner. NPP is fastest at 3×3 and 5×5 for every image from 256×256
up; halo is fastest for those filters at 64×64 and 128×128, and for every filter from 7×7 up,
except a single cell (7×7 at 3200×1800, NPP). That cell is a near-tie: NPP leads by 3.3%, within
WSL2 noise.

### 3.4 Against the libraries (all borders and batch sizes, from `scripts/margins.py`)

Ratios are the library's median time divided by halo's, so above 1 means halo is faster.

| | Cells | Library faster than halo | Median ratio | Range | Median by filter size |
|---|---|---|---|---|---|
| cuDNN (zero border only) | 720 | **0** | 2.19 | 1.00–13.86 | 3×3: 1.35; 5×5–31×31: 2.16–2.57 |
| NPP (clamp border only) | 720 | **74** | 1.98 | 0.42–5.71 | 3×3: 0.73; 5×5: 0.68; 7×7–31×31: 1.91–1.99 |

- **cuDNN never beats halo.** Its smallest ratio is an exact tie at 128×128. The wide range
  (up to 13.86×) means cuDNN's relative cost varies strongly with image size and batch; the
  median is across all of them.
- **NPP beats halo at 3×3 and 5×5**: in the 74 cells NPP wins, its lead over halo is 1.02–2.39×
  (median 1.50×). From 7×7 up, halo is about 2× faster than NPP at every radius.

### 3.5 Cells won, and ties

| Border | halo | NPP | "cache" | "cuDNN" |
|---|---|---|---|---|
| zero | 717 | — | 1 | 2 |
| clamp | 643 | 74 | 3 | 0 |
| reflect101 | 719 | — | 1 | 0 |

Every "cache" and "cuDNN" win in this table has a margin of exactly 1.000 over the runner-up. All
are at 64×64 or 128×128, where each kernel runs for only a few microseconds and the medians of
different runners come out identical. These are exact ties, broken arbitrarily by the sort order,
and they agree with the strict check in 3.3 (cache faster than halo in 0 cells).

### 3.3 Coverage

Whole-CSV check: cache's median time is lower than halo's in **0 of 2160 cells** (every border,
batch size, filter size and image size). Maps reviewed in detail: reflect101 batch 4 (winner and
ratio), zero batch 1 (ratio), clamp batch 1 (winner).

## 4. Register counts (cache, reflect101, sm_87/sm_89)

From `cuobjdump`. Occupancy is calculated (65,536 registers/SM, 1,536 threads/SM, 256-thread
blocks) and was then confirmed by ncu (section 5).

| R | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regs | 29 | 45 | 52 | 48 | 58 | 60 | 58 | 64 | 64 | **93** | 72 | 80 | 80 | **172** |

No spills at any radius (`STACK:0 LOCAL:0`). The compiler *chose* 93 registers at R=11 and 172
at R=15. On sm_90 the same R=15 kernel compiles to 80 registers, so this is a code-generation
decision, not inherent to the algorithm. Halo uses 33–36 registers at every radius.

## 5. Profiler results (1920×1080, batch 1, reflect101)

ncu locks clocks to base frequency, so absolute times are slower than in the benchmark CSV;
compare the two variants against each other, not against the CSV.

| R | variant | time | regs | theor. occ. | achieved occ. | SM thru. | mem thru. | L1 hit | branch eff. | warp instr. | instr / tap / warp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | halo | 131 µs | 36 | 100% | 90.5% | 83.7% | 83.7% | 10.0% | 98.9% | 15.1 M | 9.3 |
| 2 | cache | 461 µs | 29 | 100% | 85.2% | 81.3% | 37.4% | 75.6% | **62.6%** | 55.5 M | 34.0 |
| 3 | halo | 205 µs | 36 | 100% | 93.3% | 95.5% | 95.5% | 14.3% | 99.1% | 21.5 M | 6.7 |
| 3 | cache | 477 µs | 45 | 83.3% | 73.2% | 84.0% | 75.6% | 87.5% | 100.0% | 50.0 M | 15.6 |
| 11 | halo | 1.92 ms | 36 | 100% | 98.3% | 99.2% | 99.2% | 21.8% | 99.6% | 130.7 M | 3.8 |
| 11 | cache | 7.31 ms | 93 | 33.3% | 32.9% | 76.5% | 50.8% | 99.0% | 100.0% | 801.6 M | 23.2 |
| 14 | halo | 3.03 ms | 36 | 100% | 98.6% | 99.3% | 99.3% | 23.0% | 99.4% | 199.3 M | 3.6 |
| 14 | cache | 10.46 ms | 80 | 50.0% | 49.5% | 76.2% | 56.4% | 99.2% | 100.0% | 1161.9 M | 21.2 |
| 15 | halo | 3.45 ms | 33 | 100% | 98.6% | 99.3% | 99.3% | 25.9% | 99.7% | 225.0 M | 3.6 |
| 15 | cache | 20.01 ms | 172 | **16.7%** | **16.4%** | **54.9%** | 34.4% | 99.4% | 100.0% | 1488.9 M | 23.7 |

Grid size was 8160 blocks (120 × 68) in every report, confirming the 1080p launch.
"instr / tap / warp" = warp instructions ÷ 65,280 warps ÷ (2R+1)² taps.

The profiler reproduces the heatmap's ratios: 3.51, 2.32, 3.82, 3.45 and 5.80 at R = 2, 3, 11,
14, 15, against ~3.4, ~2.3, ~3.8, ~3.5 and ~5.7 on the map.

## 6. Why halo wins

**6.1 Cache executes about 6× as many instructions per tap.** At large R, halo spends ~3.6
warp instructions per tap: a shared-memory load and a fused multiply-add, with the coefficient
read directly from constant memory. Cache spends ~21–24: deciding whether the neighbour is in
the tile, computing its global address, the reflect101 index arithmetic, the load and the
select. Memory is not the problem: cache's L1 hit rate is 75–99% (so L1 does serve the border
reads, which is the premise of PMPP §7.5) and its memory throughput is 34–76%. The cost is the
per-tap bookkeeping. This also explains why the border mode matters for cache and not for
halo: halo applies the border rule once per element during its tile load; cache applies it
inside the per-tap path.

**6.2 Register pressure causes occupancy cliffs at R=11 and R=15.** Measured achieved
occupancy matches the calculated values: 33% at R=11 (2 blocks/SM) and 16% at R=15 (1 block/SM),
against 50% at R=14. From R=14 to R=15, taps grow 1.14× and cache's instructions 1.28×, but its
time grows 1.91× and SM throughput drops from 76% to 55%: with 8 warps per SM there is too
little parallel work to hide latency. This is the jump at 31×31 and the bump at 23×23.

**6.3 The 7×7 dip comes from cache at R=2, not halo.** Cache at R=2 has 62.6% branch
efficiency (every other row is ~100%) and executes *more* instructions than at R=3 despite
fewer taps. Most likely the compiler kept divergent branches for R=2 and predicated them away
for R≥3. So the ratio is inflated at 5×5 rather than low at 7×7.
<!-- TODO: confirm by comparing the SASS of cache R=2 and R=3 on ncu's Source page. -->

**6.4 Halo is limited by the shared-memory instruction path.** In every halo report, SM
throughput and memory throughput are identical (up to 99.3%). The warp-stall breakdown at R=15
identifies the unit: the top stall is **MIO throttle, 15.3 cycles per issued instruction**, meaning
warps wait because the queue that feeds shared-memory load instructions is full. The shared-memory
*data* pipe is only at 49.5%, so the limit is the number of shared-load instructions per cycle, not
the bytes they move. Constant-cache misses on the filter coefficients are also present (1.47 cycles)
but hidden behind the MIO wait. L2 use is 1.4%. Bank conflicts are negligible (~45 per block at
R=15, against ~7,700 shared loads per block). (An earlier version of this section said "limited by
shared-memory throughput"; the stall data refined that.)

Summary: neither kernel is limited by DRAM. Halo is limited by the rate of shared-memory load
instructions (MIO queue). Cache is limited by instruction count, and at R=11 and R=15
additionally by occupancy.

## 7. Decision

On the 4060, `Variant::Auto` selects halo at every radius: `cache_max_radius` is set so that
cache is never chosen, and `test_selector` is updated to match.

## 8. Caveats

- WSL2 adds timing noise; the 512×512 column of the ratio map is consistently higher than its
  neighbours and is unexplained (possibly noise, possibly power-of-two pitch effects).
- Inputs smaller than the 24 MB L2 stay cache-resident across timed runs, which flatters
  small-image timings for every runner equally.
- Profiles are at base clocks and batch 1; the benchmark is at boost clocks and batch 1/4/8.

## 9. Follow-ups

- Orin NX (sm_87): done for MAXN_SUPER, see section 10. Still open: the deployment power mode
  (25 W subset measured, analysis pending; 15 W not yet run) and real footage (`filter_demo`).
- Optional: `__launch_bounds__(256, 3)` on cache to separate the occupancy cost (6.2) from the
  instruction cost (6.1).
- Register tiling (each thread computes 2–4 adjacent outputs): fewer shared-load instructions
  per multiply-add (the 4060's MIO limit) and fewer constant-coefficient reads per multiply-add
  (the Orin's constant-cache limit); with wider tiles, a fuller tile-load pass and fewer barriers
  per output (the Orin's small-filter limit). See section 10.4.
- A fairer cache variant would skip border checks entirely in interior blocks (most blocks at
  1080p), removing most of the per-tap bookkeeping.

## 10. Jetson Orin NX (sm_87): the deployment GPU

### 10.1 Board and measurement conditions

| | |
|---|---|
| Board | Jetson Orin NX 16 GB, Engineering Reference Developer Kit Super |
| Software | L4T R36.4.7 (JetPack 6.2 series), CUDA 12.6 (nvcc 12.6.68), cuDNN 9.20 (built for CUDA 12.9), NPP 12.3 |
| GPU | sm_87, 8 SMs, 1,536 threads and 65,536 registers per SM, 164 KB shared memory per SM, 4 MB L2 |
| Memory | 15.3 GB shared between CPU and GPU |
| Build | `-DCMAKE_CUDA_ARCHITECTURES=87`, Release |
| Power mode | MAXN_SUPER, `jetson_clocks` (GPU pinned at 1173 MHz, EMC at 3199 MHz), fan at full |
| Thermal (quick run) | GPU clock 1171–1173 MHz for the whole run, peak 65.9 °C, peak module input 21.0 W |

### 10.2 Correctness on sm_87

All six suites pass. `compute-sanitizer` memcheck, racecheck and synccheck report 0 errors on
`test_correctness` (on Jetson the sanitizer needs root). cuDNN 9.20 runs correctly against the
board's CUDA 12.6 (`test_baselines`). `cuobjdump` shows **identical register counts on sm_87 and
sm_89** for both kernels at every radius (cache: 172 at R=15, 93 at R=11; halo: 30–36), and ncu
shows identical instruction counts (e.g. halo R=15: 225.0 M vs 225.2 M). Every difference below
is therefore the hardware, not the code.

### 10.3 Full sweep (`results/orin-maxn_super.csv`)

8640 rows, 0 errors, 3 h 35 min. **Cache is faster than halo in 0 of 2160 cells.** Repeat
measurements of the 4K cells hours apart agree within 0.99–1.01 for every runner (cache included;
on the 4060 cache varied ~20% between runs).

| Measure | RTX 4060 | Orin NX |
|---|---|---|
| Cells won (Zero / Reflect101 / Clamp) | halo 717 / 719 / 643, NPP 74 (rest: exact ties) | **halo 720 / 720 / 635, NPP 85** |
| Halo over cache, Reflect101, median (range) | 3.38× (1.11–6.04) | **5.08× (1.18–8.45)** |
| Halo over cache, Zero, median | 1.93× | **2.46×** |
| cuDNN ÷ halo time, median (range); cuDNN faster | 2.19 (1.00–13.86); 0 cells | **2.50 (1.00–4.81); 0 cells** |
| NPP ÷ halo time at 3×3 / 5×5 | 0.73 / 0.68 | **0.45 / 0.49** |
| NPP ÷ halo time, 7×7 to 31×31 | 1.91–1.99 | **1.51–1.90** |

Halo time per 1080p frame (batch 1, MAXN_SUPER): 3×3 0.46 ms, 7×7 0.66 ms, 15×15 2.0 ms,
31×31 9.2–9.5 ms. At 4K, 31×31 takes ~37 ms per frame.

At 3×3, halo moves the minimum traffic (16.6 MB per 1080p frame) at an effective ~37 GB/s,
NPP at ~86 GB/s. On the 4060 this gap was hidden because the frame fit in its 24 MB L2.

**Data handling, for traceability:**
- The sweep's cuDNN rows for Zero border at 3840×2160, batches 4 and 8 (30 cells) were replaced by
  measurements taken one cell per process. In the sweep, 25 of them failed with
  `CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED`; all 30 succeed in fresh processes.
- A separate 4K re-run (batches 1 and 4) had been appended to the sweep CSV; the duplicates were
  removed, keeping the sweep's own rows. The re-run files are kept as repeat measurements
  (`results/repeat/`).

**cuDNN memory on the Orin.** Run alone at 1080p and 1440p, peak memory in use was 9,132 MB for
cuDNN against 3,141 MB (halo) and 3,158 MB (NPP), about 6 GB more, and the memory stayed allocated
across cells. Over the 3½-hour sweep this exhausted the board's memory at 4K. halo and NPP add
nothing measurable above their image buffers. A separate leak on cuDNN's setup-failure path
(handle and descriptors not released when the constructor throws) was fixed in
`cudnn_baseline.cuh`; it does not account for the growth.

### 10.4 Profiles: why the Orin behaves differently (1080p, batch 1, Reflect101)

| R | halo time | cache time | halo faster by | cache achieved occupancy | halo SM / memory throughput |
|---|---|---|---|---|---|
| 1 | 0.455 ms | 0.768 ms | 1.69× | 80.5% | 61.8% / 31.6% |
| 2 | 0.540 ms | 1.823 ms | 3.38× | 83.8% | 76.1% / 48.8% |
| 3 | 0.675 ms | 1.892 ms | 2.80× | 69.7% | 86.3% / 65.8% |
| 11 | 5.01 ms | 28.81 ms | 5.76× | 31.8% | 79.0% / 76.9% |
| 14 | 8.09 ms | 41.30 ms | 5.10× | 47.9% | 76.1% / 74.9% |
| 15 | 9.16 ms | 76.68 ms | 8.37× | 16.0% | 75.4% / 75.1% |

- **Cache behaves exactly as on the 4060**, in proportion: the same occupancy cliffs (33% at R=11,
  16% at R=15), the same branch-efficiency problem at small R (63–69% at R=1–2), and a nearly
  constant 3.8–4.0× slowdown, the ratio of the two GPUs' SM count × clock.
- **Halo, large filters: limited by constant-cache misses.** At R=15 the top stall is the
  immediate constant cache (5.8 cycles per issued instruction, 44% of all stall cycles): the 961
  coefficients (3.8 KB) don't stay in the fastest constant cache. The shared-memory data pipe is
  at 73.6% and L2 at 1.4%, so the 4 MB L2 is irrelevant here. On the 4060 the same kernel is
  limited by the MIO queue (section 6.4), with constant-cache misses present but hidden.
- **Halo slows only ~2.65× from the 4060** while cache slows ~3.9×. Per clock, the Orin's SMs issue
  ~0.65 of halo's instructions per scheduler against ~0.46 on the 4060 (at its base clock, which
  ncu uses by default), because the 4060 stalls on the MIO queue. 3.76 (raw SM × clock ratio)
  ÷ 1.4 ≈ 2.67, matching the measurement.
- **Halo, small filters: limited by the tile load.** At R=1 the top stalls are global-load latency
  (long scoreboard, 6.2 cycles) and the barrier after the tile load (4.7 cycles): ~60% of 18 cycles
  between instructions. L2 is at 9.6% and the shared-memory pipe at 21.9%, so it is latency, not
  bandwidth. Structurally, an 18×18 tile loaded by 256 threads takes two passes, the second only
  68 elements, and every warp waits at the barrier for it. This is why NPP wins 3×3 and 5×5.
  (ncu reports DRAM read 0% on this board, which is taken as "not measured" on Jetson: the frame
  cannot fit in the L2.)

**Optimisation targets, from measurement:**

| Filter size | Limit | What addresses it |
|---|---|---|
| Large, 4060 | shared-load instructions (MIO queue full) | register tiling; vectorised shared loads |
| Large, Orin | constant-coefficient fetches | register tiling (coefficient reused across K outputs) |
| Small, Orin | global-load latency and barrier wait | wider tiles (fuller load pass, fewer barriers per output); `float4` global loads; `cp.async` |

### 10.5 Selector

`plot_heatmap.py` suggests `cache_max_radius = 0` for every border (cache never wins at any
measured radius), consistent with the default of `-1`. No per-device setting is needed.

<!-- TODO 10.6: deployment power mode (25 W subset: clocks and compare.py summary; 15 W). -->
<!-- TODO 10.7: real footage (filter_demo images and video, per-frame p99 against 33.3 ms). -->
