"""Winner margins from a bench CSV: who wins each cell, by how much, and halo vs each library."""
import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/4060.csv"
d = pd.read_csv(path, comment="#")
d = d[d.status == "ok"]
k = ["border", "batch", "radius", "width", "height"]

ranked = d.sort_values("median_ms").groupby(k)
best = ranked.nth(0).set_index(k)
second = ranked.nth(1).set_index(k)
m = best[["runner", "median_ms"]].join(second[["runner", "median_ms"]], rsuffix="_2nd")
m["margin"] = m.median_ms_2nd / m.median_ms

pd.set_option("display.width", 200)
print("Cells won, by border and runner:")
print(m.groupby(["border", "runner"]).size().unstack(fill_value=0))
print("\nMargin of the winner over the runner-up:")
print(m.groupby(["border", "runner", "runner_2nd"]).margin.describe()[["count", "min", "50%", "max"]].round(2))
print("\nTen narrowest wins:")
print(m.sort_values("margin").head(10)[["runner", "runner_2nd", "margin"]].round(3))

h = d[d.runner == "halo"].set_index(k).median_ms
for lib in ["cudnn", "npp"]:
    r = (d[d.runner == lib].set_index(k).median_ms / h).dropna()
    if len(r):
        print(f"\nhalo vs {lib}: {len(r)} cells; {lib} time / halo time: "
              f"min {r.min():.2f}, median {r.median():.2f}, max {r.max():.2f}; "
              f"{lib} faster in {(r < 1).sum()} cells")
        print("  median by radius:", r.groupby(level="radius").median().round(2).to_dict())