"""Manuscript figures, drawn from the tables in results/tables/.

Each figure is regenerated from a committed CSV, so no number is typed in here.

Usage, from the repository root:

    python src/make_figures.py                 # all figures
    python src/make_figures.py --figures 1     # one figure
    python src/make_figures.py --out results/figures --dpi 400
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger("make_figures")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLES = REPO_ROOT / "results" / "tables"
DEFAULT_OUT = REPO_ROOT / "results" / "figures"

# Terms in stacking order: additive main effects, then two-way, then the
# three-way term pooled with error (single-replicate design).
TERMS = [
    "A head group",
    "B ester tail",
    "C isocyanide tail",
    "A x B",
    "A x C",
    "B x C",
    "A x B x C + error",
]
LEGEND_LABELS = [
    "A, head group",
    "B, ester tail",
    "C, isocyanide tail",
    "A x B",
    "A x C",
    "B x C",
    "A x B x C + error",
]
# Vivid palette in the spirit of the fishualize R package (saturated reef-fish
# hues). These are not that package's own values: its palettes ship as binary R
# data, so they cannot be read here. Replace the constants below with exact
# codes from fishualize::fish() if an exact match is wanted.
FISH_NAVY = "#13294B"
FISH_BLUE = "#1A6FC4"
FISH_SKY = "#7FCDEE"
FISH_RED = "#B3261E"
FISH_ORANGE = "#E2690C"
FISH_YELLOW = "#F2B705"
FISH_GREY = "#BDBDBD"
INK = "#1A1A1A"

# Additive main effects in one hue family, two-way interactions in another,
# the pooled three-way term neutral. Hatching carries the same split, so the
# groups survive greyscale printing.
COLORS = [FISH_NAVY, FISH_BLUE, FISH_SKY, FISH_RED, FISH_ORANGE, FISH_YELLOW,
          FISH_GREY]
HATCHES = ["", "", "", "//", "//", "//", "xx"]

CELL_LABELS = {"hela": "HeLa", "raw": "RAW 264.7"}


def style(dpi: int) -> None:
    """Base size 9 pt, annotation 8 pt, ticks 7 pt; open frame; tight bbox."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            # Times New Roman on Windows; Liberation Serif and Nimbus Roman are
            # metric-compatible substitutes elsewhere.
            "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                           "FreeSerif", "DejaVu Serif"],
            "mathtext.fontset": "stix",      # Times-compatible maths
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.titleweight": "regular",
            "legend.fontsize": 8,
            "legend.frameon": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def figure_1(tables: Path, out: Path) -> Path:
    """Exact variance decomposition, with the additive ceiling marked."""
    df = pd.read_csv(tables / "01_factorial_decomposition.csv")
    shares, additive = {}, {}
    for cell in ("hela", "raw"):
        sub = df[df.cell_line == cell].set_index("component")["pct_variance"]
        shares[cell] = [float(sub[t]) for t in TERMS]
        total = float(sum(shares[cell]))
        if abs(total - 100.0) > 0.01:
            raise ValueError(f"{cell}: shares sum to {total:.3f}%, not 100%")
        additive[cell] = sum(shares[cell][:3])
        logger.info("%s additive ceiling R2 = %.4f", cell, additive[cell] / 100)

    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    fig.subplots_adjust(bottom=0.33, top=0.86, left=0.16, right=0.97)
    x = np.array([0.0, 1.0])
    width = 0.5
    bottoms = np.zeros(2)
    for i, label in enumerate(LEGEND_LABELS):
        vals = np.array([shares["hela"][i], shares["raw"][i]])
        ax.bar(x, vals, width, bottom=bottoms, color=COLORS[i], edgecolor="white",
               linewidth=0.6, hatch=HATCHES[i], label=label)
        bottoms += vals

    for xi, cell in zip(x, ("hela", "raw")):
        ax.plot([xi - width / 2 - 0.07, xi + width / 2 + 0.07],
                [additive[cell]] * 2, color=INK, lw=1.6,
                solid_capstyle="butt", zorder=5)
    ax.annotate(f"{additive['hela']:.1f}%", xy=(x[0] - width / 2 - 0.09, additive["hela"]),
                ha="right", va="center", fontsize=8, color=INK, zorder=6)
    ax.annotate(f"{additive['raw']:.1f}%", xy=(x[1] + width / 2 + 0.09, additive["raw"]),
                ha="left", va="center", fontsize=8, color=INK, zorder=6)

    # The largest identifiable term in RAW 264.7, mid-stack and so not readable
    # off the axis. It is the term a marginal analysis cannot see.
    axc_mid = sum(shares["raw"][:4]) + shares["raw"][4] / 2
    ax.annotate(f"{shares['raw'][4]:.1f}%", xy=(x[1], axc_mid), ha="center",
                va="center", fontsize=7, color=INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.88))

    ax.set_xticks(x)
    ax.set_xticklabels([CELL_LABELS["hela"], CELL_LABELS["raw"]])
    ax.set_xlim(-0.62, 1.62)
    ax.set_ylabel("Share of transfection variance (%)")
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(
        f"Additive effects bound any additive attribution\n"
        f"at {additive['hela']:.0f}% in HeLa and {additive['raw']:.0f}% in RAW 264.7"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2,
              handlelength=1.3, handleheight=0.9, labelspacing=0.35,
              columnspacing=1.0, borderpad=0)

    path = out / "fig1_variance_decomposition.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 2: representation ceilings against achieved performance
# --------------------------------------------------------------------------- #

REPR_ORDER = [
    "maccs_167",
    "morgan_r3_16384_bin", "morgan_r3_2048_bin",
    "morgan_r2_16384_bin", "morgan_r2_2048_bin",
    "morgan_r3_16384_cnt", "morgan_r3_2048_cnt",
    "morgan_r2_16384_cnt", "morgan_r2_2048_cnt",
    "onehot_reference",
]
REPR_LABELS = {
    "maccs_167": "MACCS keys",
    "morgan_r2_2048_bin": "r2, 2048, binary",
    "morgan_r2_16384_bin": "r2, 16384, binary",
    "morgan_r3_2048_bin": "r3, 2048, binary",
    "morgan_r3_16384_bin": "r3, 16384, binary",
    "morgan_r2_2048_cnt": "r2, 2048, counts",
    "morgan_r2_16384_cnt": "r2, 16384, counts",
    "morgan_r3_2048_cnt": "r3, 2048, counts",
    "morgan_r3_16384_cnt": "r3, 16384, counts",
    "onehot_reference": "component identity",
}


def figure_2(tables: Path, out: Path) -> Path:
    """Exact ceiling against attained R2, per representation and cell line."""
    df = pd.read_csv(tables / "14_fingerprint_variants.csv")
    if not df.ceiling_exact.all():
        raise ValueError("a ceiling in table 14 is not exact; check the feature dtypes")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    fig.subplots_adjust(left=0.23, right=0.985, top=0.80, bottom=0.20, wspace=0.17)
    y = np.arange(len(REPR_ORDER))

    for ax, cell in zip(axes, ("hela", "raw")):
        sub = df[df.cell_line == cell].set_index("representation")
        ceil = np.array([sub.loc[r, "ceiling_R2"] for r in REPR_ORDER])
        got = np.array([sub.loc[r, "R2_mean"] for r in REPR_ORDER])
        err = np.array([sub.loc[r, "R2_sd"] for r in REPR_ORDER])

        ax.barh(y, ceil, height=0.66, facecolor="none", edgecolor="#5A5A5A",
                linewidth=0.9, label="ceiling (exact)")
        ax.barh(y, got, height=0.40, color=FISH_BLUE, edgecolor="none",
                label="attained")
        ax.errorbar(got, y, xerr=err, fmt="none", ecolor=FISH_NAVY,
                    elinewidth=0.9, capsize=1.6)

        ax.set_xlim(0, 1.19)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(CELL_LABELS[cell])
        ax.set_ylim(-0.7, len(REPR_ORDER) - 0.3)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([REPR_LABELS[r] for r in REPR_ORDER])

    # Two annotations, in the panel where the contrast is sharpest.
    hela = df[df.cell_line == "hela"].set_index("representation")
    for repr_name in ("morgan_r2_2048_bin", "morgan_r2_2048_cnt"):
        i = REPR_ORDER.index(repr_name)
        pct = hela.loc[repr_name, "pct_of_ceiling"]
        axes[0].annotate(f"{pct:.0f}% of ceiling",
                         xy=(hela.loc[repr_name, "ceiling_R2"] + 0.025, i),
                         ha="left", va="center", fontsize=7, color=INK)

    fig.supxlabel("$R^2$", fontsize=9, y=0.045)
    fig.suptitle("Binary fingerprints nearly fill a low ceiling; counts raise the "
                 "ceiling and leave more of it unused", x=0.015, y=0.97,
                 ha="left", fontsize=9)
    axes[1].legend(loc="lower right", handlelength=1.3, borderpad=0.2)

    path = out / "fig2_representation_ceilings.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 3: leave-one-component-out level recovery
# --------------------------------------------------------------------------- #

PROTOCOL_LABELS = {"LOHGO": "head group",
                   "LOTO": "ester tail",
                   "LOICO": "isocyanide tail"}
PROTOCOL_ORDER = ["LOHGO", "LOTO", "LOICO"]


def figure_3(tables: Path, out: Path) -> Path:
    """Level-recovery excess over a structurally blind reference."""
    df = pd.read_csv(tables / "12_component_extrapolation.csv")
    ecfp = df[df.representation == "ecfp4"]
    blind = df[df.representation == "onehot"]
    if not np.allclose(blind.level_slope_excess, 0):
        raise ValueError("the blind reference should have zero excess by construction")

    fig, ax = plt.subplots(figsize=(3.3, 3.2))
    fig.subplots_adjust(left=0.34, right=0.96, top=0.80, bottom=0.30)
    height = 0.34
    colors = {"hela": FISH_BLUE, "raw": FISH_ORANGE}
    y = np.arange(len(PROTOCOL_ORDER))

    for k, cell in enumerate(("hela", "raw")):
        sub = ecfp[ecfp.cell_line == cell].set_index("protocol")
        vals = np.array([sub.loc[p, "level_slope_excess"] for p in PROTOCOL_ORDER])
        errs = np.array([sub.loc[p, "level_slope_sd"] for p in PROTOCOL_ORDER])
        offs = y + (height / 2 if k == 0 else -height / 2)
        ax.barh(offs, vals, height=height, color=colors[cell],
                edgecolor=INK, linewidth=0.5, label=CELL_LABELS[cell],
                hatch="" if k == 0 else "//")
        ax.errorbar(vals, offs, xerr=errs, fmt="none", ecolor="#333333",
                    elinewidth=0.8, capsize=1.6)

    ax.axvline(0, color=INK, lw=1.0, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([PROTOCOL_LABELS[p] for p in PROTOCOL_ORDER])
    ax.set_ylim(-0.6, 2.9)
    ax.invert_yaxis()
    ax.set_xlabel("Level-recovery slope, excess over blind")
    ax.set_xlim(-1.0, 0.85)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("Component extrapolation helps most in RAW 264.7\n"
                 "and hurts for the isocyanide tail in both",
                 x=0.015, y=0.985, ha="left", va="top", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              handlelength=1.3, borderpad=0, columnspacing=1.4)

    path = out / "fig3_level_recovery.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 4: algorithm benchmark under two preprocessing configurations
# --------------------------------------------------------------------------- #

def figure_4(tables: Path, out: Path) -> Path:
    """Published against scaled configuration, buffered LOCO, five algorithms."""
    pub = pd.read_csv(tables / "16_buffered_LOCO_legacy.csv").set_index("model")
    sca = pd.read_csv(tables / "16_buffered_LOCO_corrected.csv").set_index("model")
    models = list(sca.sort_values("R2_mean", ascending=True).index)

    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.80, bottom=0.34)
    y = np.arange(len(models))
    for i, m in enumerate(models):
        a, b = float(pub.loc[m, "R2_mean"]), float(sca.loc[m, "R2_mean"])
        ax.plot([a, b], [i, i], color="#9E9E9E", lw=1.4, zorder=1,
                solid_capstyle="round")
    ax.scatter([sca.loc[m, "R2_mean"] for m in models], y, s=26, marker="D",
               color=FISH_BLUE, zorder=3, label="scaled")
    ax.scatter([pub.loc[m, "R2_mean"] for m in models], y, s=30, marker="o",
               facecolor="none", edgecolor=INK, linewidth=1.2,
               zorder=4, label="published")
    unchanged = [m for m in models
                 if abs(float(pub.loc[m, "R2_mean"]) - float(sca.loc[m, "R2_mean"])) < 0.002]
    for m in unchanged:                       # one aligned column, clear of every marker
        ax.annotate("unchanged", xy=(0.47, models.index(m)), ha="left",
                    va="center", fontsize=7, color="#6B6B6B")

    ax.set_yticks(y)
    ax.set_yticklabels([m.replace("RandomForest", "Random forest") for m in models])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel("Pooled $R^2$, buffered leave-one-cluster-out")
    ax.set_xlim(-0.1, 0.54)
    ax.axvline(0, color="#CFCFCF", lw=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Scaling reorders the benchmark:\nthe MLP moves from fourth to first")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2,
              handlelength=1.0, borderpad=0, columnspacing=1.4)

    path = out / "fig4_algorithm_benchmark.png"
    fig.savefig(path)
    plt.close(fig)
    return path


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES,
                        help="directory holding the result tables")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="directory to write figures into")
    parser.add_argument("--figures", type=int, nargs="+", choices=sorted(FIGURES),
                        default=sorted(FIGURES), help="which figures to draw")
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(message)s")
    style(args.dpi)
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.figures:
        path = FIGURES[number](args.tables, args.out)
        logger.info("Wrote %s", path)


if __name__ == "__main__":
    main()
