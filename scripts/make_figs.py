"""Generates the result figures from the simulation and hardware summaries in data/."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "simulation", "representations")
OUT = os.path.join(os.path.dirname(__file__), "..", "figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = 3.45  # IEEE column width (in)
C = {"native": "#0072B2", "xy": "#0072B2", "perm": "#56B4E9", "binary": "#D55E00",
     "onehot": "#7F7F7F", "dw": "#E69F00", "lehmer": "#009E73", "surj": "#009E73",
     "hard": "#CC79A7", "rand": "#000000"}

# Fig. 2: ideal QAOA P(opt) vs depth
q = json.load(open(f"{R}/qaoa_summary.json"))
fig, axs = plt.subplots(1, 2, figsize=(COL * 2, 2.3))
lab = {"onehot": "One-hot", "dw": "Domain-wall", "binary": "Binary", "xy": "XY mixer",
       "perm": "Permutation mixer", "hard": "Capacity in mixer"}
mk = {"onehot": "o", "dw": "s", "binary": "^", "xy": "D", "perm": "v", "hard": "P"}
for ax, fam, title in [(axs[0], "tsp", "(a) TSP, 5 cities"), (axs[1], "gap", "(b) Assignment, 5 tasks x 3 agents")]:
    for k, v in q.items():
        f, enc = k.split()
        if f != fam: continue
        p = np.arange(1, len(v["p_opt"]) + 1)
        ax.plot(p, v["p_opt"], marker=mk[enc], ms=3.5, color=C[enc], label=f"{lab[enc]} ({v['qubits']} q)")
    ax.set_yscale("log"); ax.set_xlabel("QAOA depth $p$"); ax.set_title(title, loc="left")
    ax.set_xticks(range(1, 6)); ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.25), columnspacing=1.0, handlelength=1.8)
axs[0].set_ylabel("P(opt), ideal simulation")
fig.savefig(f"{OUT}/fig2_qaoa_ideal.pdf"); plt.close(fig)

# Fig. 3: MIS held-out, native vs QUBO weights
m = json.load(open(f"{R}/qoblib/validate_mis.json"))
m = sorted(m, key=lambda g: g["n"])
x = np.arange(len(m))
fig, ax = plt.subplots(figsize=(COL, 2.0))
for key, lab_, c, mk_, off in [("native", "Native", C["native"], "o", -0.2), ("qubo_A1.2", "QUBO, $A=1.2A^*$", C["binary"], "s", 0.0),
                               ("qubo_A2.0", "QUBO, $A=2A^*$", C["onehot"], "^", 0.2)]:
    ax.scatter(x + off, [g[key]["hit"] * 100 for g in m], s=12, marker=mk_, color=c, label=lab_, zorder=3, lw=0)
    ax.axhline(np.mean([g[key]["hit"] * 100 for g in m]), color=c, lw=0.7, ls="--", alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels([str(g["n"]) for g in m], rotation=60)
ax.set_xlabel("Held-out graph (number of vertices)"); ax.set_ylabel("Optimal samples (%)")
ax.set_ylim(-3, 105); ax.legend(frameon=False, loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0))
fig.savefig(f"{OUT}/fig3_mis_holdout.pdf"); plt.close(fig)

# Fig. 4: hardware batch 2, P(opt) vs random baseline
h = json.load(open(f"{R}/hw2/hw2_summary.json"))["means"]
order = [("tsp_lehmer", "TSP\nLehmer"), ("tsp_binary", "TSP\nbinary"), ("tsp_xy", "TSP\nXY"),
         ("gap_surj", "GAP\nsurjective"), ("gap_dw", "GAP\ndomain-wall"), ("gap_xy", "GAP\nXY")]
fig, ax = plt.subplots(figsize=(COL * 2, 2.0))
w = 0.2; xx = np.arange(len(order))
series = [(1, "Uniform random", "#BBBBBB"), (0, "Ideal QAOA ($p=1$)", "#56B4E9"),
          (2, "ibm_fez, no mitigation", "#0072B2"), (3, "ibm_fez, twirling + DD", "#D55E00")]
for i, (ci, lab_, c) in enumerate(series):
    ax.bar(xx + (i - 1.5) * w, [h[k][ci] * 100 for k, _ in order], w, color=c, label=lab_, lw=0)
ax.set_yscale("log"); ax.set_ylim(1e-3, 60); ax.set_ylabel("P(opt) (%)"); ax.set_xticks(xx); ax.set_xticklabels([l for _, l in order])
ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0)); ax.grid(axis="y", lw=0.3, alpha=0.5)
for i, (k, _) in enumerate(order):
    r = h[k][2] / h[k][1]
    top = max(h[k][c_] for c_ in range(4)) * 100
    ax.text(i + 0.5 * w, top * 1.8, (f"{r:.0f}" if r >= 2 else f"{r:.1f}") + r"$\times$", ha="center", fontsize=6.5, color="#0072B2")
fig.savefig(f"{OUT}/fig4_hw_vs_random.pdf"); plt.close(fig)

# Fig. 5: twirling configurations, batch 4
t = json.load(open(f"{R}/mech/hw4_summary.json"))
d = t["popt_feas_sub"]; ci = t["ci95_feas_approx"]
cfg = [("ibm", "IBM default\n(all layers)"), ("total", "Ours,\nall layers"), ("cost", "Ours, cost +\nstate prep"), ("mixer", "Ours,\nmixer only")]
cases = [("gap_xy", "GAP, XY mixer", C["xy"], "o"), ("tsp_xy", "TSP, XY mixer", C["perm"], "s"), ("tsp_binary", "TSP, binary", C["binary"], "^")]
fig, ax = plt.subplots(figsize=(COL, 2.2))
xx = np.arange(len(cfg))
for j, (k, lab_, c, mk_) in enumerate(cases):
    base = d[k]["plain"][1]
    y = [(d[k][cf][1] / base - 1) * 100 for cf, _ in cfg]
    # error on ratio: propagate both binomial half-widths
    e = [100 * (d[k][cf][1] / base) * math.hypot(ci[k] / d[k][cf][1], ci[k] / base) for cf, _ in cfg]
    ax.errorbar(xx + (j - 1) * 0.18, y, yerr=e, fmt=mk_, ms=4, color=c, label=lab_, capsize=1.5, elinewidth=0.7)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(xx); ax.set_xticklabels([l for _, l in cfg]); ax.set_ylabel("Change in feasible samples\nvs. no twirling (%)")
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.savefig(f"{OUT}/fig5_twirling.pdf"); plt.close(fig)
print("ok")
