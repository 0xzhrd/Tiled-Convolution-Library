"""Side-by-side medians of two bench CSVs, matched cell by cell.

  python3 scripts/compare.py results/4060.csv results/orin-maxn_super.csv [col=value ...]

Optional filters select cells, e.g.  width=3840 batch=4 radius=15  or  runner=halo border=zero.
Prints each matching cell's status and median in both files and the ratio second/first, then a
per-runner summary of that ratio over the cells both files measured successfully.
"""
import os
import sys

import pandas as pd

if len(sys.argv) < 3:
    sys.exit(__doc__)

paths = sys.argv[1:3]
filters = dict(arg.split("=", 1) for arg in sys.argv[3:])
key = ["runner", "border", "radius", "width", "height", "batch"]
names = [os.path.splitext(os.path.basename(p))[0] for p in paths]


def load(path, name):
    d = pd.read_csv(path, comment="#")
    d = d.set_index(key)[["status", "median_ms"]]
    return d.add_suffix("_" + name)


a, b = (load(p, n) for p, n in zip(paths, names))
m = a.join(b, how="outer")

for col, val in filters.items():
    if col not in key:
        sys.exit(f"unknown filter column '{col}' (use one of {', '.join(key)})")
    m = m[m.index.get_level_values(col).astype(str) == val]

ratio = f"{names[1]}/{names[0]}"
m[ratio] = m[f"median_ms_{names[1]}"] / m[f"median_ms_{names[0]}"]

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 1000)
print(m.round(3).to_string())

both_ok = m[(m[f"status_{names[0]}"] == "ok") & (m[f"status_{names[1]}"] == "ok")]
if len(both_ok):
    print(f"\n{ratio}, cells ok in both files, by runner:")
    s = both_ok.groupby(level="runner")[ratio].describe()[["count", "min", "50%", "max"]]
    print(s.round(2).to_string())