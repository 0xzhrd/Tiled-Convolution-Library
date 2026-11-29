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

**6.4 Halo is limited by shared-memory throughput.** In every halo report, SM throughput and
memory throughput are identical (up to 99.3%), meaning the same unit, the L1/shared-memory
pipe, is the busiest in both. Halo is at the hardware limit of its design. Its shared-memory
bank conflicts are negligible (~45 per block at R=15, against ~7,700 shared loads per block).
<!-- TODO: confirm the bottleneck unit in the Memory Workload Analysis section of a halo report. -->

Summary: neither kernel is limited by DRAM. Halo is limited by on-chip shared-memory
bandwidth. Cache is limited by instruction count, and at R=11 and R=15 additionally by
occupancy.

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

- Orin NX (sm_87): rerun sweep and profiles. sm_87 shares the register counts above, so the
  same cliffs are expected; the smaller memory system may change the halo bottleneck.
- Optional: `__launch_bounds__(256, 3)` on cache to separate the occupancy cost (6.2) from the
  instruction cost (6.1).
- Halo is shared-memory-bound, so its next speed-up is register tiling: each thread computes
  2–4 adjacent outputs and reuses loaded values, cutting shared loads per multiply-add.
- A fairer cache variant would skip border checks entirely in interior blocks (most blocks at
  1080p), removing most of the per-tap bookkeeping.