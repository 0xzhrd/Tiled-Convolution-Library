"""Extract the crossover metrics from profiles/*.ncu-rep into one markdown table."""
import csv, glob, io, re, subprocess

METRICS = [  # (column, ncu metric name)
    ("grid",        "launch__grid_size"),
    ("time_ns",     "gpu__time_duration.sum"),
    ("regs",        "launch__registers_per_thread"),
    ("blk_lim_reg", "launch__occupancy_limit_registers"),
    ("theo_occ%",   "sm__maximum_warps_per_active_cycle_pct"),
    ("ach_occ%",    "sm__warps_active.avg.pct_of_peak_sustained_active"),
    ("sm_thru%",    "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
    ("mem_thru%",   "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
    ("L1_hit%",     "l1tex__t_sector_hit_rate.pct"),
    ("smem_confl",  "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"),
    ("branch_eff%", "smsp__sass_average_branch_targets_threads_uniform.pct"),
    ("inst_M",      "smsp__inst_executed.sum"),
]

rows = []
for path in glob.glob("profiles/*_reflect101.ncu-rep"):
    m = re.search(r"(halo|cache)_r(\d+)_", path)
    out = subprocess.run(["ncu", "--import", path, "--page", "raw", "--csv", "--print-units", "base"],
                         capture_output=True, text=True, check=True).stdout
    table = list(csv.reader(io.StringIO(out)))
    header, data = table[0], table[2]          # row 1 holds the units
    val = dict(zip(header, data))
    row = [m.group(1), int(m.group(2))]
    for col, name in METRICS:
        v = val.get(name, "n/a").replace(",", "")
        if col == "inst_M" and v != "n/a":
            v = f"{float(v) / 1e6:.1f}"
        row.append(v)
    rows.append(row)

rows.sort(key=lambda r: (r[1], r[0] != "halo"))
cols = ["variant", "R"] + [c for c, _ in METRICS]
print("| " + " | ".join(cols) + " |")
print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")