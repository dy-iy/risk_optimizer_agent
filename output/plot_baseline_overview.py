"""Regenerate the 4 overview baseline comparison charts (accuracy, macro-f1, runtime, tokens).

Compares only our Simple vote + LR configuration against the 6 baselines,
using a unified 7-method numbering and a high-contrast, colorblind-conscious palette.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import numpy as np

# ---------------------------------------------------------------------------
# Unified method metadata (7 methods across all 4 overview charts)
# ---------------------------------------------------------------------------
METHODS = [
    ("1", "Simple vote + LR (Ours)", "#1B4F8A", "ours"),
    ("2", "DataSculpt Base",         "#0E9F8E", "ws"),
    ("3", "Snorkel LabelModel",      "#7A9E2B", "ws"),
    ("4", "RuleCleaner",             "#7E57C2", "ws"),
    ("5", "LF + MeTaL + BERT/LR",    "#C93B6B", "ws"),
    ("6", "DeepSeek 0-shot",         "#E0631B", "llm"),
    ("7", "DeepSeek 3-shot",         "#E6B325", "llm"),
]

# Grouped x-coordinates to visually separate Ours | Weak Supervision | DeepSeek
X_POS = np.array([0.0, 1.15, 2.05, 2.95, 3.85, 5.0, 5.9])
BAR_WIDTH = 0.68

DATASETS = [
    "SMS",
    "YouTube",
    "IMDb",
    "Yelp",
    "AGNews",
    "CHECKED",
    "EDOS",
    "YouTube Collusion Scam",
]

# Special status tags: "NA" -> N/A (×), "PENDING" -> Pending (△)
DATA = {
    "accuracy": {
        "SMS":                    [98.60, 96.60, 68.40, 80.40, 93.60, 96.40, 98.00],
        "YouTube":                [92.80, 77.92, 54.40, 51.60, 87.60, 91.60, 88.40],
        "IMDb":                   [85.28, 79.30, 43.04, 55.28, 76.55, 94.44, 94.16],
        "Yelp":                   [90.39, 84.98, 55.55, 55.11, 84.08, 98.50, 98.58],
        "AGNews":                 [83.89, 75.30, 54.33, 35.28, 83.51, 88.14, "PENDING"],
        "CHECKED":                [97.41, 97.08, "NA",  "NA",  96.94, 97.41, 95.29],
        "EDOS":                   [80.70, 73.10, 13.93, 59.18, 73.43, 70.43, 68.13],
        "YouTube Collusion Scam": [98.44, 88.11, 50.39, 86.23, 94.84, 98.28, 97.65],
    },
    "macro-f1": {
        "SMS":                    [96.84, 92.89, 40.86, 71.59, 83.95, 92.86, 95.90],
        "YouTube":                [92.69, 77.27, 63.91, 56.30, 87.32, 91.45, 88.08],
        "IMDb":                   [85.28, 79.28, 53.49, 55.26, 76.54, 94.48, 94.23],
        "Yelp":                   [90.29, 84.71, 63.90, 55.07, 83.80, 98.51, 98.68],
        "AGNews":                 [83.84, 74.73, 64.82, 34.69, 83.41, 87.99, "PENDING"],
        "CHECKED":                [49.34, 77.62, "NA",  "NA",  75.14, 70.39, 63.07],
        "EDOS":                   [61.84, 50.15, 14.62, 55.11, 48.21, 68.20, 66.45],
        "YouTube Collusion Scam": [98.41, 88.10, 64.00, 86.21, 94.74, 98.25, 97.62],
    },
    "runtime": {
        "SMS":                    [640.707, 189.69,  1.65,   7.80,   14.17,   253.91,  203.98],
        "YouTube":                [943.354, 159.50,  2.14,  23.49,    7.76,   118.74,  103.83],
        "IMDb":                   [705.198, 734.14,  3.10,  28.01,  147.35,  1010.57, 1451.96],
        "Yelp":                   [992.082, 1232.57, 3.30,  26.08,  261.81,  1668.33, 1661.83],
        "AGNews":                 [1046.191, 2141.28, 83.85, 186.49, 1308.75, 5563.38, "PENDING"],
        "CHECKED":                [946.602, 215.88,  "NA",   "NA",   28.53,   155.36,  186.63],
        "EDOS":                   [301.53,  227.79,  6.98,  66.97,  170.58,  1681.56, 1993.84],
        "YouTube Collusion Scam": [903.76,  220.30,  1.50,  78.74,   43.56,   366.57,  469.93],
    },
    "tokens": {
        "SMS":                    [161100, 89339,  0,    0,    0, 37368,   91726],
        "YouTube":                [201445, 70463,  0,    0,    0, 21851,   38613],
        "IMDb":                   [181052, 175771, 0,    0,    0, 773403,  2628807],
        "Yelp":                   [262288, 236987, 0,    0,    0, 826622,  2201208],
        "AGNews":                 [170215, 140483, 0,    0,    0, 1297405, "PENDING"],
        "CHECKED":                [234677, 107527, "NA", "NA", 0, 88248,   290123],
        "EDOS":                   [57483,  69240,  0,    0,    0, 489297,  909275],
        "YouTube Collusion Scam": [409910, 94804,  0,    0,    0, 372291,  1773622],
    },
    "lf-coverage": {
        "SMS":                    [87.40, 63.04, 82.00, 98.60, 39.60],
        "YouTube":                [70.40, 74.72, 73.20, 82.80, 92.80],
        "IMDb":                   [29.52, 90.78, 54.16, 100.0, 87.84],
        "Yelp":                   [84.08, 91.67, 70.13, 99.95, 83.92],
        "AGNews":                 [56.15, 37.72, 66.65, 100.0, 69.18],
        "CHECKED":                [91.53, 84.33, "NA",  "NA",  60.47],
        "EDOS":                   [43.32, 24.17, 20.13, 99.55, 14.13],
        "YouTube Collusion Scam": [80.59, 83.26, 56.18, 100.0, 56.18],
    },
}


def format_si(val, _pos=None):
    if val == 0:
        return "0"
    if abs(val) >= 1_000_000:
        v = val / 1_000_000
        return f"{v:g}M"
    if abs(val) >= 1_000:
        v = val / 1_000
        return f"{v:g}k"
    return f"{val:g}"


def make_figure(metric_key, ylabel, is_pct=False, vary_y=False, show_zero_tokens=False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Adjust subplot spacing to leave generous bottom room for the grouped legend
    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.255, wspace=0.28, hspace=0.40)

    for ax, ds in zip(axes.flat, DATASETS):
        vals = DATA[metric_key][ds]
        numeric_vals = [v for v in vals if isinstance(v, (int, float))]
        ymax = 100.0 if is_pct else (max(numeric_vals) * 1.12 if numeric_vals else 1.0)

        # Horizontal grid behind bars
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.65, color="#E2E8F0")
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

        # Draw bars / status markers
        for idx, (x, val, (_, _, color, _)) in enumerate(zip(X_POS, vals, METHODS)):
            if val == "NA":
                ax.plot(x, ymax * 0.045, marker="x", markersize=6.2,
                        markeredgewidth=1.4, color="#64748B", clip_on=False)
            elif val == "PENDING":
                ax.plot(x, ymax * 0.048, marker="^", markersize=6.2,
                        markerfacecolor="none", markeredgecolor="#64748B",
                        markeredgewidth=1.3, clip_on=False)
            elif show_zero_tokens and val == 0:
                ax.plot([x - BAR_WIDTH * 0.34, x + BAR_WIDTH * 0.34], [0, 0],
                        color=color, linewidth=2.4, solid_capstyle="butt", clip_on=False, zorder=4)
            else:
                # Subtle emphasis border only on Ours (idx == 0)
                edge = "#0F2F57" if idx == 0 else "none"
                lw = 0.7 if idx == 0 else 0.0
                ax.bar(x, val, width=BAR_WIDTH, color=color, edgecolor=edge,
                       linewidth=lw, zorder=3)

        ax.set_title(ds, fontsize=11.5, fontweight="bold", color="#1E293B", pad=9)
        ax.set_xticks(X_POS)
        ax.set_xticklabels([m[0] for m in METHODS], fontsize=9.8, color="#334155")
        ax.tick_params(axis="x", length=3, width=0.8, pad=4)
        ax.tick_params(axis="y", labelsize=9.2, length=3, width=0.8)
        ax.set_xlim(X_POS[0] - 0.65, X_POS[-1] + 0.65)

        if is_pct:
            ax.set_ylim(0, 106)
            ax.set_yticks([0, 25, 50, 75, 100])
            # Only show y-tick labels on leftmost column for cleaner grid
            if ax not in (axes[0, 0], axes[1, 0]):
                ax.set_yticklabels([])
        else:
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_si))

    # Shared axis labels
    fig.text(0.018, 0.59, ylabel, va="center", ha="center", rotation="vertical",
             fontsize=12.0, color="#1E293B")
    fig.text(0.525, 0.205, "Method", va="center", ha="center",
             fontsize=11.5, color="#1E293B")

    # Divider line above legend
    line = plt.Line2D([0.075, 0.98], [0.180, 0.180], transform=fig.transFigure,
                      color="#CBD5E1", linewidth=0.9)
    fig.add_artist(line)

    # Custom 3-column grouped legend
    cols = [
        ("Our method", 0.085, [m for m in METHODS if m[3] == "ours"]),
        ("Weak supervision baselines", 0.365, [m for m in METHODS if m[3] == "ws"]),
        ("DeepSeek baselines", 0.720, [m for m in METHODS if m[3] == "llm"]),
    ]
    header_y = 0.153
    row_step = 0.029

    for title, x0, items in cols:
        fig.text(x0, header_y, title, fontsize=10.2, fontweight="bold",
                 color="#1E293B", va="center", ha="left")
        for r, (num, label, color, _) in enumerate(items):
            y = header_y - (r + 1) * row_step
            rect = Rectangle((x0, y - 0.0085), 0.012, 0.016,
                             transform=fig.transFigure, facecolor=color, edgecolor="none")
            fig.add_artist(rect)
            fig.text(x0 + 0.019, y, num, fontsize=9.8, fontweight="bold",
                     color="#1E293B", va="center", ha="left")
            fig.text(x0 + 0.036, y, label, fontsize=9.8, color="#334155",
                     va="center", ha="left")

    # Bottom status markers & notes
    note_y = 0.016
    fig.text(0.085, note_y, "×", fontsize=11, fontweight="bold", color="#64748B", va="center")
    fig.text(0.100, note_y, "N/A", fontsize=9.2, color="#64748B", va="center")
    fig.text(0.145, note_y, "△", fontsize=10, color="#64748B", va="center")
    fig.text(0.161, note_y, "Pending", fontsize=9.2, color="#64748B", va="center")
    if show_zero_tokens:
        fig.text(0.235, note_y, "—", fontsize=11, fontweight="bold", color="#64748B", va="center")
        fig.text(0.253, note_y, "Zero tokens", fontsize=9.2, color="#64748B", va="center")
    if vary_y:
        fig.text(0.98, note_y, "Y-axis ranges vary by dataset.",
                 fontsize=9.0, color="#64748B", va="center", ha="right")

    return fig


def make_coverage_figure():
    """Dedicated 5-method (LF-based) coverage chart sharing exact IDs 1–5 and colors."""
    lf_methods = METHODS[:5]
    x_pos = np.array([0.0, 1.15, 2.05, 2.95, 3.85])
    bar_w = 0.68

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.93, bottom=0.255, wspace=0.28, hspace=0.40)

    for ax, ds in zip(axes.flat, DATASETS):
        vals = DATA["lf-coverage"][ds]
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.65, color="#E2E8F0")
        ax.xaxis.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

        for idx, (x, val, (_, _, color, _)) in enumerate(zip(x_pos, vals, lf_methods)):
            if val == "NA":
                ax.plot(x, 4.8, marker="x", markersize=6.4,
                        markeredgewidth=1.4, color="#64748B", clip_on=False)
            else:
                edge = "#0F2F57" if idx == 0 else "none"
                lw = 0.7 if idx == 0 else 0.0
                ax.bar(x, val, width=bar_w, color=color, edgecolor=edge,
                       linewidth=lw, zorder=3)
                ax.text(x, val + 2.2, f"{val:g}", ha="center", va="bottom",
                        fontsize=8.0, color="#1E293B", fontweight="semibold" if idx == 0 else "normal")

        ax.set_title(ds, fontsize=11.5, fontweight="bold", color="#1E293B", pad=9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([m[0] for m in lf_methods], fontsize=9.8, color="#334155")
        ax.tick_params(axis="x", length=3, width=0.8, pad=4)
        ax.tick_params(axis="y", labelsize=9.2, length=3, width=0.8)
        ax.set_xlim(x_pos[0] - 0.65, x_pos[-1] + 0.65)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 25, 50, 75, 100])
        if ax not in (axes[0, 0], axes[1, 0]):
            ax.set_yticklabels([])

    fig.text(0.018, 0.59, "LF coverage (%)", va="center", ha="center", rotation="vertical",
             fontsize=12.0, color="#1E293B")
    fig.text(0.525, 0.205, "Method", va="center", ha="center",
             fontsize=11.5, color="#1E293B")

    line = plt.Line2D([0.075, 0.98], [0.180, 0.180], transform=fig.transFigure,
                      color="#CBD5E1", linewidth=0.9)
    fig.add_artist(line)

    # 2-column grouped legend matching the exact visual hierarchy of the other 4 figures
    cols = [
        ("Our method", 0.18, [m for m in lf_methods if m[3] == "ours"]),
        ("Weak supervision baselines", 0.50, [m for m in lf_methods if m[3] == "ws"]),
    ]
    header_y = 0.160
    row_step = 0.0265

    for title, x0, items in cols:
        fig.text(x0, header_y, title, fontsize=10.2, fontweight="bold",
                 color="#1E293B", va="center", ha="left")
        for r, (num, label, color, _) in enumerate(items):
            y = header_y - (r + 1) * row_step
            rect = Rectangle((x0, y - 0.008), 0.012, 0.0155,
                             transform=fig.transFigure, facecolor=color, edgecolor="none")
            fig.add_artist(rect)
            fig.text(x0 + 0.019, y, num, fontsize=9.8, fontweight="bold",
                     color="#1E293B", va="center", ha="left")
            fig.text(x0 + 0.036, y, label, fontsize=9.8, color="#334155",
                     va="center", ha="left")

    note_y = 0.014
    fig.text(0.085, note_y, "×", fontsize=11, fontweight="bold", color="#64748B", va="center")
    fig.text(0.100, note_y, "N/A", fontsize=9.2, color="#64748B", va="center")
    fig.text(0.98, note_y, "DeepSeek direct-classification baselines do not use labeling functions.",
             fontsize=8.8, color="#64748B", va="center", ha="right")

    return fig


def main():
    root = Path(__file__).resolve().parent.parent
    paper_img_dir = root / "论文" / "图片和附件"
    overview_dir = root / "output" / "overview"
    overview_dir.mkdir(parents=True, exist_ok=True)
    paper_img_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("accuracy", "Accuracy (%)",          True,  False, False),
        ("macro-f1", "Macro-F1 (%)",          True,  False, False),
        ("runtime",  "Reported total time (s)", False, True,  False),
        ("tokens",   "Total tokens",          False, True,  True),
    ]

    for key, ylabel, is_pct, vary_y, zero_tok in specs:
        fig = make_figure(key, ylabel, is_pct=is_pct, vary_y=vary_y, show_zero_tokens=zero_tok)
        fig.savefig(paper_img_dir / f"{key}.png", dpi=300)
        fig.savefig(overview_dir / f"{key}.png", dpi=300)
        fig.savefig(overview_dir / f"{key}.pdf")
        plt.close(fig)
        print(f"Saved {key}.png (paper & overview) and {key}.pdf (overview)")

    cov_fig = make_coverage_figure()
    cov_fig.savefig(paper_img_dir / "lf-coverage.png", dpi=300)
    cov_fig.savefig(overview_dir / "lf-coverage.png", dpi=300)
    cov_fig.savefig(overview_dir / "lf-coverage.pdf")
    plt.close(cov_fig)
    print("Saved lf-coverage.png (paper & overview) and lf-coverage.pdf (overview)")


if __name__ == "__main__":
    main()
