"""Poster figures, drawn from the existing result tables only (nothing is computed or fitted).

Reads   results/analysis/tables/accuracy_by_rung.csv, results/analysis/tables/required_rung.csv,
        results/main/capability.csv
Writes  poster/figures/fig{1..4}_*.png (400 dpi) and .pdf (vector)

Run from the study folder:  python3 poster/make_figures.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "analysis" / "tables"
CAPABILITY = ROOT / "results" / "main" / "capability.csv"
OUT = Path(__file__).resolve().parent / "figures"

# Template colours (from the poster template's XML) and an ordinal green ramp checked with the
# dataviz validator (--ordinal, surface #F1F3F2: all checks pass).
GREEN, DARK, LIGHT, BOX = "#006633", "#004B2B", "#EAF3EE", "#F1F3F2"
INK, MUTED, GRID = "#202423", "#5A615E", "#C9CFCC"
RAMP = ["#5BB282", "#2A8C55", "#006633", "#003D1F"]
ACCENT = "#B0561B"  # the one exception in figure 4 (not a status colour, labelled in text)

# Calibri (the template's font) is not installed; Liberation Sans is the closest sans available.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Calibri", "Carlito", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.linewidth": 0.6, "savefig.transparent": True,
})
WIDTH = 6.55  # inches: the inner width of a poster column's visual box


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 400}), ("pdf", {})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
    plt.close(fig)


def gates_per_layer():
    """CNOT gates per entangling layer of each topology, and its mean Meyer-Wallach capability."""
    rows = read_csv(CAPABILITY)
    return ({int(r["rung"]): int(r["n_pairs"]) for r in rows},
            {int(r["rung"]): float(r["mean"]) for r in rows})


# ---------------------------------------------------------------------------- figure 1: design
def fig_design():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.05))
    ax.set_xlim(0, 11.3)
    ax.set_ylim(-0.75, 8.15)
    ax.axis("off")
    y = {q: 7 - q for q in range(8)}           # qubit 0 at the top
    groups = [((0, 1, 2), "interaction group\n(order 3)"), ((4, 5), "interaction group\n(order 2)")]
    additive = (3, 6, 7)
    x_wire0, x_wire1 = 2.45, 9.2
    x_enc, x_rot, x_c1, x_c2, x_meas = 3.15, 4.45, 5.3, 5.95, 8.75

    # shaded bands for the two interaction groups
    for qs, _ in groups:
        top, bot = y[min(qs)] + 0.42, y[max(qs)] - 0.42
        ax.add_patch(Rectangle((x_wire0 - 0.1, bot), x_wire1 - x_wire0 + 0.2, top - bot,
                               facecolor=LIGHT, edgecolor="none", zorder=0))
    # repeated-layer bracket
    ax.add_patch(Rectangle((3.95, -0.45), 2.45, 8.27, facecolor="none", edgecolor=MUTED,
                           linestyle=(0, (3, 2)), linewidth=0.7, zorder=1))
    ax.text(5.18, 7.95, "trainable layer, repeated twice", ha="center", va="bottom", fontsize=7.5,
            color=MUTED)

    for q in range(8):
        ax.plot([x_wire0, x_wire1], [y[q], y[q]], color=MUTED, lw=0.8, zorder=1)
        ax.text(x_wire0 - 0.12, y[q], r"$|0\rangle$", ha="right", va="center", fontsize=8)
        for x, label, w, fc in ((x_enc, rf"$R_Y(x_{q})$", 0.86, "white"),
                                (x_rot, r"$R(\theta)$", 0.62, "white"),
                                (x_meas, r"$\langle Z\rangle$", 0.55, "white")):
            ax.add_patch(FancyBboxPatch((x - w / 2, y[q] - 0.3), w, 0.6,
                                        boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=fc, edgecolor=GREEN, lw=0.8, zorder=3))
            ax.text(x, y[q], label, ha="center", va="center", fontsize=7.5, zorder=4)

    def cnot(x, c, t):
        ax.plot([x, x], [y[c], y[t]], color=DARK, lw=1.1, zorder=2)
        ax.plot(x, y[c], "o", ms=4.2, color=DARK, zorder=3)
        ax.plot(x, y[t], "o", ms=9, mfc="white", mec=DARK, mew=1.1, zorder=3)
        ax.plot([x, x], [y[t] - 0.17, y[t] + 0.17], color=DARK, lw=1.1, zorder=4)

    cnot(x_c1, 0, 1)
    cnot(x_c2, 1, 2)
    cnot(x_c1, 4, 5)

    # left labels: which features interact
    for qs, label in groups:
        ax.text(0.92, (y[min(qs)] + y[max(qs)]) / 2, label, ha="center", va="center", fontsize=7.5,
                color=DARK, fontweight="bold")
    for q in additive:
        ax.text(0.92, y[q], "additive feature", ha="center", va="center", fontsize=7.5, color=MUTED)

    # entangling-gate callout
    ax.text(7.3, 3.5, "entangling gates", ha="center", va="center", fontsize=7.5, color=DARK,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                                         edgecolor="none"), zorder=5)
    for xy in ((x_c2 + 0.05, y[2] + 0.2), (x_c1 + 0.12, y[5] + 0.2)):
        ax.annotate("", xy=xy, xytext=(6.6, 3.5),
                    arrowprops=dict(arrowstyle="-", color=DARK, lw=0.6), zorder=4)

    # linear readout
    ax.add_patch(FancyBboxPatch((9.7, y[7] - 0.3), 1.5, y[0] - y[7] + 0.6,
                                boxstyle="round,pad=0,rounding_size=0.1", facecolor=LIGHT,
                                edgecolor=GREEN, lw=0.8, zorder=3))
    ax.text(10.45, 3.5, "linear\ncombination\nof all\n" + r"$\langle Z_i\rangle$" + "\n\n" + r"$\rightarrow$ class",
            ha="center", va="center", fontsize=7.5, zorder=4)
    for q in range(8):
        ax.plot([x_meas + 0.28, 9.7], [y[q], y[q]], color=GREEN, lw=0.5, zorder=2)

    ax.text(5.9, -0.68, r"order-3 group: $\cos x_0 \cos x_1 \cos x_2$ needs a path of 2 CNOT gates;"
            r" order-2 group: 1 gate; additive features: none", ha="center", va="top", fontsize=7.5,
            color=INK)
    save(fig, "fig1_design")


# -------------------------------------------------------------------------- figure 2: pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(WIDTH, 1.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.95)
    ax.axis("off")
    steps = [
        ("Labelled\ndata", "features and\nclass labels", False),
        ("Classical\nanalysis", "forward selection\nover cos x, sin x\nand their products", False),
        ("Interaction\ngroups", "which features\ninteract, and\nthe group order", False),
        ("Entangler\ntopology", "one CNOT path\nper detected\ngroup", False),
        ("Circuit training\nand evaluation", "against the true,\nmismatched, ring\nand complete", True),
    ]
    w, gap = 1.78, 0.25
    for i, (title, body, pending) in enumerate(steps):
        x0 = 0.05 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x0, 0.12), w, 1.55, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor="white" if not pending else LIGHT, edgecolor=GREEN,
                                    lw=0.9, linestyle="-" if not pending else (0, (3, 2))))
        ax.text(x0 + w / 2, 1.55, title, ha="center", va="top", fontsize=7.8, fontweight="bold",
                color=DARK)
        ax.text(x0 + w / 2, 0.22, body, ha="center", va="bottom",
                fontsize=7.0, color=INK, linespacing=1.15)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x0 + w + 0.03, 0.9), (x0 + w + gap - 0.03, 0.9),
                                         arrowstyle="-|>", mutation_scale=9, color=GREEN, lw=1.0))
        if pending:
            ax.text(x0 + w / 2, 1.8, "in progress", ha="center", va="center", fontsize=7.2,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=GREEN, edgecolor="none"))
    save(fig, "fig2_pipeline")


# ------------------------------------------------------- figure 3: accuracy against capability
def fig_accuracy():
    rows = read_csv(TABLES / "accuracy_by_rung.csv")
    orders = [2, 4, 6, 8]
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    ax.axhline(50, color=GRID, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.text(0.995, 51.2, "chance level", ha="right", va="bottom", fontsize=7, color=MUTED,
            transform=ax.get_yaxis_transform())
    for order, color, mk in zip(orders, RAMP, markers):
        sel = sorted((r for r in rows if r["task"] == f"int_{order}"), key=lambda r: int(r["rung"]))
        q = [float(r["capability"]) for r in sel]
        m = [100 * float(r["test_acc_mean"]) for r in sel]
        sd = [100 * float(r["test_acc_sd"]) for r in sel]
        ax.errorbar(q, m, yerr=sd, color=color, lw=1.6, marker=mk, ms=4.2, mec="white", mew=0.6,
                    elinewidth=0.8, capsize=1.8, zorder=3, label=f"interaction order {order}")
        k = order - 1                                            # predicted topology index
        ax.plot(q[k], m[k], "o", ms=12, mfc="none", mec=color, mew=1.3, zorder=4)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(40, 103)
    ax.set_xlabel("Entangling capability of the topology (Meyer–Wallach measure, 0 to 1)")
    ax.set_ylabel("Mean test accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", ms=10, mfc="none", mec=INK, mew=1.1, ls="none"))
    labels.append("predicted topology (order − 1 CNOT gates)")
    ax.legend(handles, labels, loc="center", ncol=2, frameon=False, bbox_to_anchor=(0.38, 0.36),
              handletextpad=0.4, columnspacing=1.2)
    ax.text(0.0, -0.31, "Ten nested topologies; mean ± SD over five independent data draws "
            "(1000 test samples each).", transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
    save(fig, "fig3_accuracy_vs_capability")


# ------------------------------------------------------ figure 4: required topology vs order
def fig_required():
    rows = {r["task"]: r for r in read_csv(TABLES / "required_rung.csv")}
    gates, cap = gates_per_layer()
    fig, ax = plt.subplots(figsize=(WIDTH, 3.25))
    xs = list(range(1, 9))
    ax.plot(xs, [x - 1 for x in xs], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for x in xs:
        req = int(rows[f"int_{x}"]["required rung"])
        pred = int(rows[f"int_{x}"]["predicted rung"])
        exact = req == pred
        ax.plot(x, gates[req], "o", ms=7.5, color=GREEN if exact else ACCENT, mec="white", mew=0.8,
                zorder=3)
    r8 = int(rows["int_8"]["required rung"])
    ax.annotate(f"order 8: one topology above the prediction\n(ring of {gates[r8]} gates, "
                f"capability {cap[r8]:.2f})", xy=(8, gates[r8]), xytext=(7.7, 7.45), fontsize=7.5,
                color=ACCENT, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.7, shrinkB=5))
    add = rows["add_curved"]
    ax.plot(0, gates[int(add["required rung"])], "D", ms=6.5, color=GREEN, mec="white", mew=0.8,
            zorder=3)
    ax.set_xticks([0] + xs)
    ax.set_xticklabels(["additive\ncontrol"] + [str(x) for x in xs])
    ticks = list(range(0, 9))
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{g}  ({cap[g]:.2f})" for g in ticks])
    ax.set_xlim(-0.6, 8.5)
    ax.set_ylim(-0.6, 8.9)
    ax.set_xlabel("Interaction order of the task")
    ax.set_ylabel("Required topology: CNOT gates\nper layer (capability)")
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles = [Line2D([], [], marker="o", color=GREEN, ls="none", ms=6.5, mec="white"),
               Line2D([], [], marker="o", color=ACCENT, ls="none", ms=6.5, mec="white"),
               Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=1.0)]
    ax.legend(handles, ["matches the prediction", "differs from the prediction", "theory: order − 1"],
              loc="upper left", frameon=False, ncol=1, bbox_to_anchor=(0.0, 1.02))
    save(fig, "fig4_required_topology")


if __name__ == "__main__":
    fig_design()
    fig_pipeline()
    fig_accuracy()
    fig_required()
    print("figures written to", OUT)
