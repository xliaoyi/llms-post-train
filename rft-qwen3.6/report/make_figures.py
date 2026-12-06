"""Figures for the report, from results/trials.csv (native+audit metric only).

usage: python make_figures.py <trials.csv> <outdir>
"""
import csv, sys, json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
MODELS = [("base", "Base"), ("lora_native", "LoRA-N"), ("lora_joint", "LoRA-NA")]
COL = {"base": "#257de0", "lora_native": "#f47230", "lora_joint": "#00b894"}
TEXT, GRID = "#222222", "#d9d9d9"
DAGGER = {"ana-eng003", "ana-eng004", "ana-eng005", "ana-eng006",
          "coupon-effectiveness", "supplier-payment-optimization", "three-way-matching", "marketo001", "shopify002"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": "#888888", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

# y[model][task] = list of 0/1 (native AND audit)
y = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(src)):
    y[r["model"]][r["task"]].append(int(r["native_plus_audit"]))
tasks = sorted(y["base"])
A = {m: np.array([y[m][t] for t in tasks]) for m, _ in MODELS}  # (17, 8)

rng = np.random.default_rng(0)
B, T, K = 10000, len(tasks), A["base"].shape[1]
ti = rng.integers(0, T, (B, T))
boot = {}
for m, _ in MODELS:
    ai = rng.integers(0, K, (B, T, K))
    boot[m] = A[m][ti[..., None], ai].mean(axis=(1, 2)) * 100
stats = {}
for m, _ in MODELS:
    d = boot[m] - boot["base"]
    stats[m] = dict(rate=A[m].mean() * 100, lo=np.percentile(boot[m], 2.5), hi=np.percentile(boot[m], 97.5),
                    d=(A[m].mean() - A["base"].mean()) * 100, dlo=np.percentile(d, 2.5), dhi=np.percentile(d, 97.5))

# Per-round rates (attempt k of every task = round k), tests
import itertools
from scipy import stats as sst
rounds = {m: A[m].mean(0) * 100 for m, _ in MODELS}
signs = np.array(list(itertools.product([1, -1], repeat=T)))
for m, _ in MODELS:
    stats[m].update(mean=rounds[m].mean(), std=rounds[m].std(ddof=1))
    if m != "base":
        d = A[m].sum(1) - A["base"].sum(1)
        stats[m]["p_task"] = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-9))
        stats[m]["p_round"] = float(sst.ttest_ind(rounds[m], rounds["base"], equal_var=False).pvalue)
json.dump(stats, open(f"{out}/fig_stats.json", "w"), indent=1)
for m in stats:
    print(m, {k: round(v, 3) for k, v in stats[m].items()})

# Figure 1: per-round success with mean +- std; difference vs base with 95% interval and p
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.15, 1.45), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.08))
ys = np.arange(len(MODELS))[::-1]
for (m, lab), yy in zip(MODELS, ys):
    s = stats[m]
    jit = (np.arange(len(rounds[m])) % 3 - 1) * 0.09
    a1.scatter(rounds[m], yy + jit, s=7, color=COL[m], alpha=0.45, lw=0, zorder=2)
    a1.plot([s["mean"] - s["std"], s["mean"] + s["std"]], [yy, yy], color=COL[m], lw=2, solid_capstyle="round", zorder=3)
    a1.plot(s["mean"], yy, "o", ms=5, color=COL[m], mec="white", mew=1, zorder=4)
    a1.text(s["mean"], yy + 0.26, f"{s['mean']:.1f}$\\pm${s['std']:.1f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    if m != "base":
        a2.plot([s["dlo"], s["dhi"]], [yy, yy], color=COL[m], lw=2, solid_capstyle="round")
        a2.plot(s["d"], yy, "o", ms=5, color=COL[m], mec="white", mew=1)
        a2.text(s["d"], yy + 0.26, f"{s['d']:+.1f} ($p$={s['p_task']:.2f})", ha="center", va="bottom", fontsize=6.5, color=TEXT)
a2.axvline(0, color="#888888", lw=0.8, ls=(0, (3, 2)))
a1.set_yticks(ys); a1.set_yticklabels([l for _, l in MODELS]); a2.set_yticks([])
a1.set_xlim(10, 50); a2.set_xlim(-12, 20)
a1.set_xlabel("Success per round (%)"); a2.set_xlabel(r"$\Delta$ vs. Base (pp)")
for a in (a1, a2):
    a.set_ylim(-0.6, len(MODELS) - 0.2)
    a.grid(axis="x", color=GRID, lw=0.5); a.set_axisbelow(True)
    a.spines["left"].set_visible(a is a1)
    a.tick_params(axis="y", length=0)
fig.savefig(f"{out}/fig_main.pdf", bbox_inches="tight", pad_inches=0.02)

# Figure 2: per-task successes (of 8), tasks grouped by source
def short(t):
    s, n = t.split("__", 1)
    n = n.replace("ade-bench-", "").replace("spider2-", "").replace("dbt-", "")
    return n + (r"$^\dagger$" if n in DAGGER else ""), s
order = sorted(tasks, key=lambda t: (t.split("__")[0], -sum(A[m][tasks.index(t)].sum() for m, _ in MODELS), t))
M = np.array([[A[m][tasks.index(t)].sum() for m, _ in MODELS] for t in order])
fig, ax = plt.subplots(figsize=(3.15, 3.5))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ax.imshow(M, cmap=cmap, vmin=0, vmax=8, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7, color="white" if M[i, j] >= 5 else TEXT)
labels = [short(t)[0] for t in order]
ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=6.5)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in MODELS]); ax.xaxis.tick_top()
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
srcs = [short(t)[1] for t in order]
for i in range(1, len(srcs)):
    if srcs[i] != srcs[i - 1]:
        ax.axhline(i - 0.5, color="white", lw=2.5)
NAME = {"ade": "ADE", "deb": "DEB", "spider2": "Spider2"}
for s in dict.fromkeys(srcs):
    idx = [i for i, x in enumerate(srcs) if x == s]
    ax.text(2.62, np.mean(idx), NAME.get(s, s), rotation=270, ha="left", va="center", fontsize=7, color=TEXT)
ax.set_xticks(np.arange(-0.5, 3), minor=True); ax.tick_params(which="minor", length=0)
ax.grid(which="minor", axis="x", color="white", lw=2)
tot = M.sum(0)
ax.set_xlabel("  ".join(f"{l}: {n}/136" for (_, l), n in zip(MODELS, tot)), fontsize=7)
fig.savefig(f"{out}/fig_pertask.pdf", bbox_inches="tight", pad_inches=0.02)

# Figure 3: success by benchmark source
srcnames = ["ade", "deb", "spider2"]
fig, ax = plt.subplots(figsize=(3.15, 1.45))
w = 0.26
for k, (m, lab) in enumerate(MODELS):
    vals, ns = [], []
    for s in srcnames:
        rows = [A[m][i] for i, t in enumerate(tasks) if t.startswith(s + "__")]
        vals.append(np.mean(rows) * 100); ns.append(int(np.sum(rows)))
    x = np.arange(3) + (k - 1) * (w + 0.02)
    ax.bar(x, vals, w, color=COL[m], label=lab, edgecolor="white", linewidth=0.8)
    for xx, v, n in zip(x, vals, ns):
        ax.text(xx, v + 1, str(n), ha="center", va="bottom", fontsize=6.5, color=TEXT)
runs = {s: 8 * sum(t.startswith(s + "__") for t in tasks) for s in srcnames}
ax.set_xticks(range(3)); ax.set_xticklabels([f"{NAME[s]}\n({runs[s]} runs)" for s in srcnames])
ax.set_ylabel("Success (%)"); ax.set_ylim(0, 70)
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.12), handlelength=1)
fig.savefig(f"{out}/fig_source.pdf", bbox_inches="tight", pad_inches=0.02)
