"""Build the results table and figures from results/*/.

python analyze.py --csv data/spy_daily.csv            (SPY runs)
python analyze.py --synthetic                         (pipeline-test runs)
Outputs: results/table.csv, results/table.md, results/fig_tails.png, results/fig_sigma.png
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--csv", default="data/spy_daily.csv")
p.add_argument("--synthetic", action="store_true")
a = p.parse_args()

if a.synthetic:
    np.random.seed(42); real = np.random.standard_t(4, 6000) / np.sqrt(2.0); suffix = "_synthetic"
else:
    px = pd.read_csv(a.csv, parse_dates=["Date"]).sort_values("Date")
    lr = np.log(px["AdjClose"]).diff().dropna().values
    real = (lr - lr.mean()) / lr.std(); suffix = ""

def w2(u, v, n=2000):
    q = (np.arange(n) + 0.5) / n
    return float(np.sqrt(np.mean((np.quantile(u, q) - np.quantile(v, q)) ** 2)))

def row(name, x):
    return {"model": name, "W2": w2(x, real), "excess_kurtosis": stats.kurtosis(x),
            "q0.1%": np.quantile(x, .001), "q1%": np.quantile(x, .01),
            "q99%": np.quantile(x, .99), "q99.9%": np.quantile(x, .999),
            "KS": stats.ks_2samp(x, real).statistic}

def order(d):
    b = d.split("beta")[-1].split("_")[0] if "beta" in d else "inf"
    return float(b) if b != "inf" else 1e9

dirs = [d for d in glob.glob("results/*") if os.path.isdir(d) and d.endswith(suffix) and
        (a.synthetic or not d.endswith("_synthetic"))]
dirs = sorted(dirs, key=order)
rows = [row("Data (SPY)" if not a.synthetic else "Data", real)]
for d in dirs:
    rows.append(row(json.load(open(f"{d}/meta.json"))["tag"], np.load(f"{d}/samples.npy")))
tab = pd.DataFrame(rows).round(3)
tab.to_csv(f"results/table{suffix}.csv", index=False)
open(f"results/table{suffix}.md", "w").write(tab.to_markdown(index=False))
print(tab.to_string(index=False))

# ---- Figure 1: tails (log-scale survival of |x|) + QQ ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
grid = np.logspace(-1, np.log10(max(8, np.abs(real).max())), 200)
def surv(x): return np.array([(np.abs(x) > g).mean() for g in grid])
ax[0].loglog(grid, surv(real), "k-", lw=2.2, label=rows[0]["model"])
q = (np.arange(400) + 0.5) / 400
ax[1].plot(np.quantile(real, q), np.quantile(real, q), "k-", lw=1.5, label="45° line")
for d in dirs:
    x = np.load(f"{d}/samples.npy"); lab = json.load(open(f"{d}/meta.json"))["tag"]
    ax[0].loglog(grid, surv(x), lw=1.4, label=lab)
    ax[1].plot(np.quantile(real, q), np.quantile(x, q), ".", ms=3, label=lab)
ax[0].set_xlabel("|standardized return|"); ax[0].set_ylabel("P(|X| > x)"); ax[0].set_title("Tail fit")
ax[1].set_xlabel("data quantile"); ax[1].set_ylabel("generated quantile"); ax[1].set_title("Q–Q vs data")
for x_ in ax: x_.legend(fontsize=8); x_.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"results/fig_tails{suffix}.png", dpi=160)

# ---- Figure 2: learned sigma*(t,x) for each SBB run ----
sbb = [d for d in dirs if "SBB" in d]
if sbb:
    fig, ax = plt.subplots(1, len(sbb), figsize=(4.2 * len(sbb), 3.8), squeeze=False)
    for j, d in enumerate(sbb):
        c = np.load(f"{d}/controls.npz"); lab = json.load(open(f"{d}/meta.json"))["tag"]
        for i, t in enumerate(c["t"]):
            ax[0, j].plot(c["x"], c["sigma"][i], label=f"t={t:g}")
        ax[0, j].axhline(1.0, color="k", ls=":", lw=1, label="SB (√ε = 1)")
        ax[0, j].set_title(lab.replace("_", " ")); ax[0, j].set_xlabel("x"); ax[0, j].grid(alpha=.3)
    ax[0, 0].set_ylabel("σ*(t, x)"); ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"results/fig_sigma{suffix}.png", dpi=160)
print("saved results/table, fig_tails, fig_sigma")
