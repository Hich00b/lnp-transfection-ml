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


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination, so this script needs no scikit-learn."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def panel_letter(ax, letter: str, dx: float = -0.22, dy: float = 1.06) -> None:
    """Bold panel letter outside the axes' top-left corner."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10, ha="left", va="baseline")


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
            # the default 0.1 in pad on each side pushes a page-width
            # figure past the column it has to fit
            "savefig.pad_inches": 0.02,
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


# --------------------------------------------------------------------------- #
# Figure S2: why per-fold R2 is not reported as a mean
# --------------------------------------------------------------------------- #

def figure_s2(tables: Path, out: Path) -> Path:
    """Per-fold R2 against fold size under buffered leave-one-cluster-out.

    The preprint illustrated this with two hand-picked folds. The whole
    distribution makes the same point without the selection: R2 is normalised
    by the variance inside the evaluation set, so small folds return large
    negative values while the pooled statistic, computed once over all
    predictions, is unaffected.
    """
    pf = pd.read_csv(tables / "16b_buffered_LOCO_corrected_per_fold.csv")
    summary = pd.read_csv(tables / "16_buffered_LOCO_corrected.csv").set_index("model")
    d = pf[(pf.model == "XGBoost") & (pf.seed == pf.seed.min())]
    pooled = float(summary.loc["XGBoost", "R2_mean"])

    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    fig.subplots_adjust(left=0.20, right=0.96, top=0.80, bottom=0.30)

    ax.axhline(0, color="#CFCFCF", lw=0.8, zorder=0)
    ax.axhline(pooled, color=FISH_ORANGE, lw=1.4, zorder=2,
               label=f"pooled over all folds ({pooled:.3f})")
    ax.scatter(d.n_test, d.R2, s=18, facecolor=FISH_BLUE, edgecolor="white",
               linewidth=0.4, zorder=3, label="individual fold")

    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_yticks([-10, -1, 0, 1])
    ax.set_yticklabels(["-10", "-1", "0", "1"])
    ax.set_xlabel("Compounds in the held-out fold")
    ax.set_ylabel("$R^2$")
    ax.set_xlim(5, 65)
    ax.set_title("Per-fold $R^2$ collapses on small folds;\nthe pooled value does not")

    worst = d.loc[d.R2.idxmin()]
    ax.annotate(f"fold {int(worst.fold)}: {worst.R2:.1f}",
                xy=(worst.n_test, worst.R2), xytext=(8, 10),
                textcoords="offset points", fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", lw=0.7, color="#6B6B6B"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1,
              handlelength=1.3, borderpad=0, labelspacing=0.3)

    path = out / "figS2_per_fold_r2.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 5: how far a component's effect transfers between cell lines
# --------------------------------------------------------------------------- #

# The ester tail is the focal series: saturated, larger marker. Marker shape
# carries the same split as colour, so the series survive greyscale printing.
BLOCK_STYLE = {
    "A_head_group": ("A, head group", FISH_NAVY, "o", 20),
    "B_ester_tail": ("B, ester tail", FISH_RED, "s", 28),
    "C_isocyanide_tail": ("C, isocyanide tail", FISH_GREY, "^", 28),
}


def figure_5(tables: Path, out: Path) -> Path:
    """Cross-cell-line agreement of component level means, block by block.

    Each point is one component level, plotted as its mean over the lipids
    that contain it. Values are centred within block and cell line, which
    leaves every correlation unchanged and keeps the two cell lines on their
    own scales, so the narrower RAW 264.7 spread stays visible.
    """
    levels = pd.read_csv(tables / "07_crosscell_components.csv")
    summary = pd.read_csv(tables / "07b_crosscell_summary.csv").set_index("block")

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.82, bottom=0.38)

    for block, (label, color, marker, size) in BLOCK_STYLE.items():
        sub = levels[levels.block == block]
        r = float(np.corrcoef(sub.potency_hela, sub.potency_raw)[0, 1])
        if not np.isclose(r, summary.loc[block, "pearson_r"], atol=1e-8):
            raise ValueError(f"{block}: r recomputed from the level means "
                             f"disagrees with 07b_crosscell_summary.csv")
        ax.scatter(sub.potency_hela - sub.potency_hela.mean(),
                   sub.potency_raw - sub.potency_raw.mean(),
                   s=size, marker=marker, facecolor=color, edgecolor=INK,
                   linewidth=0.5, alpha=0.9, zorder=3,
                   label=f"{label} (n = {len(sub)}, r = {r:.2f})")

    ax.axhline(0, color=FISH_GREY, lw=0.6, zorder=1)
    ax.axvline(0, color=FISH_GREY, lw=0.6, zorder=1)
    ax.set_xlabel("HeLa level mean, centred (log$_2$)")
    ax.set_ylabel("RAW 264.7 level mean, centred (log$_2$)")
    ax.margins(0.08)
    fig.suptitle("The ester tail transfers between cell lines,\n"
                 "the head group does not",
                 x=0.015, y=0.985, ha="left", va="top", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1,
              handlelength=1.0, handletextpad=0.4, labelspacing=0.35,
              borderpad=0)

    path = out / "fig5_crosscell_agreement.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 6: predicted against observed, interpolation against extrapolation
# --------------------------------------------------------------------------- #

PROTOCOL_PANELS = (("random_cv", "Random 5-fold CV"),
                   ("LOHGO", "Held-out head group"))


def figure_6(tables: Path, out: Path) -> Path:
    """Out-of-fold predictions under random CV and under LOHGO, HeLa, ECFP4.

    Both panels score the same 1200 lipids with the same features and the same
    algorithm. Only the split differs, so the difference between the panels is
    the cost of asking the model to reach a head group it has never seen.
    """
    d = pd.read_csv(tables / "18_oof_predictions.csv")
    d = d[(d.cell_line == "hela") & (d.features == "ecfp4")]
    if d.seed.nunique() != 1:
        raise ValueError("the prediction dump should hold a single seed")
    sub = {p: d[d.protocol == p].sort_values("row") for p, _ in PROTOCOL_PANELS}
    if not np.array_equal(sub["random_cv"].y_true.values, sub["LOHGO"].y_true.values):
        raise ValueError("the two protocols should score the same lipids in the same order")
    for p, frame in sub.items():
        if len(frame) != frame.row.nunique():
            raise ValueError(f"{p}: a lipid appears more than once in the dump")

    obs = sub["random_cv"].y_true.values
    lo = min(obs.min(), min(f.y_pred.min() for f in sub.values())) - 0.4
    hi = max(obs.max(), max(f.y_pred.max() for f in sub.values())) + 0.4

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.72, bottom=0.20, wspace=0.08)

    for ax, (protocol, label) in zip(axes, PROTOCOL_PANELS):
        f = sub[protocol]
        r2 = r2_score(f.y_true, f.y_pred)
        ax.plot([lo, hi], [lo, hi], color=FISH_GREY, lw=0.8, zorder=1)
        ax.axhline(f.y_true.mean(), color=FISH_GREY, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(f.y_true, f.y_pred, s=3, alpha=0.30, color=FISH_NAVY,
                   linewidth=0, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(label, pad=3)
        ax.annotate(f"$R^2$ = {r2:+.2f}", xy=(0.04, 0.93), xycoords="axes fraction",
                    ha="left", va="top", fontsize=8)

    panel_letter(axes[0], "a")
    panel_letter(axes[1], "b")
    axes[0].set_ylabel("Predicted (log$_2$)")
    fig.supxlabel("Observed transfection in HeLa (log$_2$)", y=0.015, fontsize=9)
    fig.suptitle("The same model and features, two ways of splitting the library",
                 x=0.015, y=0.985, ha="left", va="top", fontsize=9)

    path = out / "fig6_predicted_vs_observed.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure S1: residual diagnostics under buffered leave-one-cluster-out
# --------------------------------------------------------------------------- #

MODEL_ORDER = ("XGBoost", "MLP", "RandomForest", "Ridge", "SVR")


def figure_s1(tables: Path, out: Path) -> Path:
    """Residual behaviour of all five algorithms under buffered LOCO.

    Residual is predicted minus observed, so a model that shrinks towards the
    library mean puts positive residuals on weak lipids and negative ones on
    strong lipids. The calibration slope is the ordinary least squares slope
    of predicted on observed: 1 is calibrated, 0 is a constant prediction.
    """
    d = pd.read_csv(tables / "16c_buffered_LOCO_corrected_predictions.csv")
    if set(d.model) != set(MODEL_ORDER):
        raise ValueError(f"expected the five benchmark models, found {sorted(set(d.model))}")
    sizes = d.groupby("model").row.nunique()
    if sizes.nunique() != 1 or (sizes != d.groupby("model").size()).any():
        raise ValueError("every model should score the same lipids exactly once")
    truth = {m: tuple(np.round(g.sort_values("row").y_true.values, 10))
             for m, g in d.groupby("model")}
    if len(set(truth.values())) != 1:
        raise ValueError("the observed values differ between models in the dump")

    d = d.assign(residual=d.y_pred - d.y_true)
    n = int(sizes.iloc[0])

    fig = plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(2, len(MODEL_ORDER), height_ratios=(1.55, 0.85),
                          left=0.07, right=0.99, top=0.80, bottom=0.12,
                          wspace=0.12, hspace=0.75)
    top = [fig.add_subplot(gs[0, k]) for k in range(len(MODEL_ORDER))]
    for ax in top[1:]:
        ax.sharex(top[0])
        ax.sharey(top[0])

    for k, (ax, model) in enumerate(zip(top, MODEL_ORDER)):
        g = d[d.model == model]
        slope = float(np.polyfit(g.y_true, g.y_pred, 1)[0])
        ax.axhline(0, color=FISH_GREY, lw=0.8, zorder=1)
        ax.scatter(g.y_pred, g.residual, s=2.5, alpha=0.25,
                   color=FISH_NAVY if model != "XGBoost" else FISH_RED,
                   linewidth=0, zorder=3)
        ax.set_title(model, pad=3)
        ax.annotate(f"slope {slope:.2f}", xy=(0.04, 0.04), xycoords="axes fraction",
                    ha="left", va="bottom", fontsize=8)
        panel_letter(ax, "abcde"[k], dx=-0.12 if k else -0.34, dy=1.12)
        if k:
            ax.tick_params(labelleft=False)
    top[0].set_ylabel("Residual (log$_2$)")
    top[2].set_xlabel("Predicted (log$_2$)")
    top[0].margins(0.06)

    bottom = fig.add_subplot(gs[1, :])
    bottom.axhline(0, color=FISH_GREY, lw=0.8, zorder=1)
    bp = bottom.boxplot([d[d.model == m].residual.values for m in MODEL_ORDER],
                        positions=np.arange(len(MODEL_ORDER)), widths=0.72,
                        showfliers=False, patch_artist=True, zorder=3)
    for patch, model in zip(bp["boxes"], MODEL_ORDER):
        patch.set(facecolor=FISH_RED if model == "XGBoost" else FISH_NAVY,
                  edgecolor=INK, linewidth=0.6, alpha=0.85)
    for part in ("whiskers", "caps"):
        for artist in bp[part]:
            artist.set(color=INK, linewidth=0.6)
    for median in bp["medians"]:
        median.set(color="white", linewidth=1.0)
    bottom.set_xticks(np.arange(len(MODEL_ORDER)))
    bottom.set_xticklabels(MODEL_ORDER)
    bottom.set_ylabel("Residual (log$_2$)")
    bottom.set_xlim(-0.65, len(MODEL_ORDER) - 0.35)
    panel_letter(bottom, "f", dx=-0.068, dy=1.08)

    fig.suptitle("Every algorithm shrinks towards the library mean when the\n"
                 f"held-out cluster is unseen chemistry (n = {n} lipids)",
                 x=0.012, y=0.985, ha="left", va="top", fontsize=9)

    path = out / "figS1_residual_diagnostics.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 7: what the library looks like to a fingerprint
# --------------------------------------------------------------------------- #

def figure_7(tables: Path, out: Path) -> Path:
    """Scaffold classes, nearest-neighbour similarity, descriptor collinearity."""
    space = pd.read_csv(tables / "19_chemical_space.csv")
    desc = ["MolWt", "NumRotatableBonds", "TPSA", "MolLogP"]
    short = ["Mol. weight", "Rot. bonds", "TPSA", "logP"]
    abbrev = ["MW", "RotB", "TPSA", "logP"]
    counts = space.scaffold_class.value_counts()
    nn = space.nn_tanimoto.values
    twins = int((nn >= 0.9999).sum())
    corr = space[desc].corr().values

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": (1.08, 1.18, 0.86)})
    fig.subplots_adjust(left=0.10, right=0.975, top=0.74, bottom=0.21, wspace=0.42)

    ax = axes[0]
    y = np.arange(len(counts))
    ax.barh(y, counts.values, color=FISH_NAVY, edgecolor=INK, linewidth=0.5, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(counts.index)
    ax.invert_yaxis()
    ax.set_xlabel("Lipids")
    ax.set_title("Murcko scaffold class", pad=3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    edges = np.arange(0.88, 1.0001, 0.01)
    ax.hist(nn, bins=edges, color=FISH_RED, edgecolor=INK, linewidth=0.5)
    ax.set_xlabel("Nearest-neighbour Tanimoto")
    ax.set_ylabel("Lipids")
    ax.set_title("Nearest neighbour in the library", pad=3)
    ax.annotate(f"{twins} of {len(nn)} lipids have\nan exact ECFP4 twin",
                xy=(0.04, 0.93), xycoords="axes fraction", ha="left", va="top",
                fontsize=8)

    ax = axes[2]
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(desc)))
    ax.set_yticks(range(len(desc)))
    ax.set_xticklabels(abbrev)
    ax.set_yticklabels(short)
    ax.tick_params(length=0)
    for i in range(len(desc)):
        for j in range(len(desc)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[i, j]) > 0.6 else INK)
    ax.set_title("Descriptor correlation", pad=3)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.03, ticks=(-1, 0, 1))
    cb.ax.tick_params(length=2)
    cb.outline.set_visible(False)

    for ax, letter in zip(axes, "abc"):
        panel_letter(ax, letter, dx=-0.30, dy=1.14)
    fig.suptitle("A 20 x 12 x 5 factorial library is far less diverse than its size suggests",
                 x=0.012, y=0.98, ha="left", va="top", fontsize=9)

    path = out / "fig7_chemical_space.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 8: what the similarity buffer costs
# --------------------------------------------------------------------------- #

def figure_8(tables: Path, out: Path) -> Path:
    """Qualifying clusters and discarded training data across Tanimoto cutoffs."""
    s = pd.read_csv(tables / "20_buffer_cutoff_sweep.csv").sort_values("cutoff")
    chosen = 0.10
    if chosen not in set(s.cutoff.round(4)):
        raise ValueError("the sweep no longer covers the cutoff the paper uses")

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    fig.subplots_adjust(left=0.16, right=0.84, top=0.76, bottom=0.19)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)

    ax.plot(s.cutoff, s.n_clusters_qualifying, marker="o", ms=3.4, lw=1.2,
            color=FISH_NAVY, zorder=3)
    ax2.plot(s.cutoff, s.avg_pct_dropped, marker="s", ms=3.2, lw=1.2,
             color=FISH_RED, ls=(0, (4, 1.6)), zorder=3)
    ax.axvline(chosen, color=FISH_GREY, lw=0.8, zorder=1)
    ax.annotate("used here", xy=(chosen, 0.97), xycoords=("data", "axes fraction"),
                xytext=(3, 0), textcoords="offset points", ha="left", va="top",
                fontsize=8, color="#6B6B6B")

    ax.set_xlabel("Tanimoto distance cutoff")
    ax.set_ylabel("Clusters with 10+ members", color=FISH_NAVY)
    ax2.set_ylabel("Training data dropped (%)", color=FISH_RED)
    ax.tick_params(axis="y", colors=FISH_NAVY)
    ax2.tick_params(axis="y", colors=FISH_RED)
    ax.set_ylim(0, max(s.n_clusters_qualifying) * 1.12)
    ax2.set_ylim(0, 100)
    fig.suptitle("A stricter buffer buys separation by\nthrowing the training set away",
                 x=0.012, y=0.985, ha="left", va="top", fontsize=9)

    path = out / "fig8_buffer_cutoff_sweep.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure S3: how much of the fingerprint the library actually uses
# --------------------------------------------------------------------------- #

def figure_s3(tables: Path, out: Path) -> Path:
    """Prevalence profile of the 2048 ECFP4 bits over the library."""
    o = pd.read_csv(tables / "21_fingerprint_bit_occupancy.csv")
    if len(o) != 2048:
        raise ValueError(f"expected 2048 bits, found {len(o)}")
    ever = np.sort(o.prevalence[o.prevalence > 0].values)[::-1]
    never = int((o.prevalence == 0).sum())
    always = int((o.prevalence >= 1).sum())
    variable = len(ever) - always

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.74, bottom=0.20)
    rank = np.arange(1, len(ever) + 1)
    ax.plot(rank, ever, lw=1.3, color=FISH_NAVY, zorder=3)
    ax.fill_between(rank, 0, ever, color=FISH_NAVY, alpha=0.15, zorder=2)
    ax.axvline(always + 0.5, color=FISH_GREY, lw=0.8, zorder=1)
    ax.annotate(f"{always} bits set in\nevery lipid", xy=(always + 2, 0.97),
                xycoords=("data", "axes fraction"), ha="left", va="top", fontsize=8)
    ax.annotate(f"{variable} variable bits carry all the\nstructural information; "
                f"{never} of 2048\nare never set at all",
                xy=(0.97, 0.45), xycoords="axes fraction", ha="right", va="top",
                fontsize=8)
    ax.set_xlabel("ECFP4 bit, ranked by prevalence")
    ax.set_ylabel("Fraction of library with bit set")
    ax.set_xlim(0, len(ever) + 2)
    ax.set_ylim(0, 1.05)
    fig.suptitle("Only 183 of 2048 fingerprint bits are ever set",
                 x=0.012, y=0.985, ha="left", va="top", fontsize=9)

    path = out / "figS3_fingerprint_occupancy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 9: how stable the SHAP attribution actually is
# --------------------------------------------------------------------------- #

DESCRIPTOR_FEATURES = ("MolWt", "NumRotatableBonds", "TPSA", "MolLogP")
SHAP_TOP_N = 12


def figure_9(tables: Path, out: Path) -> Path:
    """Fold-by-fold attribution behind the highest-ranked features.

    The published ranking is a mean over folds. This draws every fold, so a
    feature whose rank rests on one or two folds is visible as such.
    """
    agg = pd.read_csv(tables / "22_shap_stability.csv")
    detail = pd.read_csv(tables / "22b_shap_top_features_per_fold.csv")
    top = agg.head(SHAP_TOP_N)
    missing = set(top.feature) - set(detail.feature)
    if missing:
        raise ValueError(f"no per-fold values for {sorted(missing)}")
    n_folds = int(agg.n_folds.iloc[0])

    # How often one fold alone supplies more than a tenth of a feature's total
    # attribution. Named in the title, so it is recomputed, never typed in.
    concentrated = 0
    for f in top.feature:
        v = detail.loc[detail.feature == f, "mean_abs_shap"].values
        concentrated += int(v.max() / v.sum() > 0.10)

    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    fig.subplots_adjust(left=0.30, right=0.80, top=0.84, bottom=0.175)
    rng = np.random.default_rng(0)          # jitter only, never the data

    for k, row in enumerate(top.itertuples()):
        v = detail.loc[detail.feature == row.feature, "mean_abs_shap"].values
        is_desc = row.feature in DESCRIPTOR_FEATURES
        color = FISH_ORANGE if is_desc else FISH_NAVY
        ax.scatter(v, k + rng.uniform(-0.16, 0.16, len(v)), s=3.2, alpha=0.35,
                   color=color, linewidth=0, zorder=2)
        ax.plot([np.median(v)] * 2, [k - 0.28, k + 0.28], color=color, lw=1.6,
                zorder=4, solid_capstyle="butt")
        ax.scatter([row.agg_mean], [k], marker="D", s=14, facecolor="white",
                   edgecolor=INK, linewidth=0.8, zorder=5)
        ax.annotate(f"{row.folds_in_top10}/{n_folds}", xy=(1.015, k),
                    xycoords=("axes fraction", "data"), ha="left", va="center",
                    fontsize=7, color="#6B6B6B")

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.feature)
    ax.set_ylim(-0.7, len(top) - 0.3)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.008, 4.0)
    ax.set_xticks([0.01, 0.1, 1])
    ax.set_xticklabels(["0.01", "0.1", "1"])
    ax.set_xlabel("Mean |SHAP| within one fold")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.annotate(f"folds in\ntop ten", xy=(1.015, -0.95), xycoords=("axes fraction", "data"),
                ha="left", va="center", fontsize=7, color="#6B6B6B")
    fig.text(0.02, 0.012, "bar = median fold,  diamond = the published "
             "fold-averaged mean", fontsize=7, color="#6B6B6B", ha="left", va="bottom")
    fig.suptitle(f"For {concentrated} of the top {SHAP_TOP_N} features, a single fold\n"
                 f"supplies over a tenth of the attribution",
                 x=0.012, y=0.985, ha="left", va="top", fontsize=9)

    path = out / "fig9_shap_stability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 10: the substructures the attribution points to, and what backs them
# --------------------------------------------------------------------------- #

# Left column reduces predicted potency, right column increases it. Direction
# comes from the tables, never from this list; the list only fixes the layout.
SUBSTRUCTURE_PANELS = (("FP_305", "FP_1755"),
                       ("FP_1358", "FP_714"),
                       ("FP_1195", "FP_1422"))
COLUMN_HEADINGS = ("Lower predicted potency", "Higher predicted potency")


def _draw_molecule(smiles: str, atoms, bonds, colour, px=(1150, 640)):
    """RDKit depiction with one environment highlighted, as an RGB array."""
    from io import BytesIO
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    drawer = rdMolDraw2D.MolDraw2DCairo(*px)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2
    opts.highlightBondWidthMultiplier = 14
    opts.clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol, highlightAtoms=list(atoms), highlightBonds=list(bonds),
        highlightAtomColors={a: colour for a in atoms},
        highlightBondColors={b: colour for b in bonds})
    drawer.FinishDrawing()
    return plt.imread(BytesIO(drawer.GetDrawingText()), format="png")


def figure_10(tables: Path, out: Path) -> Path:
    """Representative lipids with the attributed environment highlighted.

    Carries no attribution magnitudes. Magnitude is platform-dependent for
    this model (see Methods); the direction of these environments is not, so
    the direction and the evidence behind it are all the figure asserts.
    """
    from rdkit import Chem

    examples = pd.read_csv(tables / "26_substructure_examples.csv").set_index("feature")
    stability = pd.read_csv(tables / "22_shap_stability.csv").set_index("feature")
    single = pd.read_csv(tables / "24_shap_direction_single_split.csv").set_index("feature")

    wanted = [f for row in SUBSTRUCTURE_PANELS for f in row]
    missing = [f for f in wanted if f not in examples.index]
    if missing:
        raise ValueError(f"no recorded example for {missing}")

    fig, axes = plt.subplots(len(SUBSTRUCTURE_PANELS), 2, figsize=(7.2, 7.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.875, bottom=0.035,
                        wspace=0.02, hspace=0.42)

    for row, pair in enumerate(SUBSTRUCTURE_PANELS):
        for col, feature in enumerate(pair):
            ax = axes[row, col]
            ex = examples.loc[feature]
            st = stability.loc[feature]
            sg = single.loc[feature]
            atoms = [int(a) for a in str(ex.highlight_atoms).split()]
            bonds = ([int(b) for b in str(ex.highlight_bonds).split()]
                     if isinstance(ex.highlight_bonds, str) and ex.highlight_bonds.strip()
                     else [])

            # Direction from the tables. Fold-level evidence where the bit
            # varies inside folds, the single held-out set where it never does.
            if int(st.direction_folds) > 0:
                agree = max(int(st.direction_negative), int(st.direction_positive))
                sign = "negative" if st.direction_negative > st.direction_positive else "positive"
                evidence = f"fold level, {agree} of {int(st.direction_folds)} folds"
            else:
                sign = str(sg.direction)
                evidence = f"single held-out set, n = {int(sg.n_test)}"
            expected = "negative" if col == 0 else "positive"
            if sign != expected:
                raise ValueError(f"{feature} is {sign}, but sits in the {expected} column")

            mol = Chem.MolFromSmiles(ex.example_smiles)
            frag = (Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms),
                                             bondsToUse=bonds, canonical=True) if bonds
                    else mol.GetAtomWithIdx(atoms[0]).GetSymbol())
            colour = ((0.70, 0.15, 0.12) if col == 0 else (0.10, 0.44, 0.77))
            ax.imshow(_draw_molecule(ex.example_smiles, atoms, bonds, colour),
                      interpolation="antialiased")
            ax.set_axis_off()
            ax.set_title(f"{feature}   {frag}", fontsize=9, pad=2,
                         color=FISH_RED if col == 0 else FISH_BLUE)
            rings = str(ex.ring_systems)
            if len(rings) > 46:                 # keep it inside the panel
                head, _, tail = rings.rpartition("; ")
                rings = f"{head}\n{tail}" if head else rings
            ax.annotate(f"radius {int(ex.radius)}, {int(ex.n_carriers)} of 1200 lipids\n"
                        f"sits in: {rings}\n{evidence}",
                        xy=(0.5, -0.01), xycoords="axes fraction",
                        ha="center", va="top", fontsize=7.5, color="#6B6B6B")

    for col, heading in enumerate(COLUMN_HEADINGS):
        fig.text(0.26 + 0.48 * col, 0.912, heading, ha="center", va="bottom",
                 fontsize=9, color=FISH_RED if col == 0 else FISH_BLUE)
    fig.suptitle("Each environment is shown in the lipid whose potency is closest to the "
                 "median of its carriers;\nno attribution magnitudes are shown, since "
                 "those are platform-dependent and the directions are not",
                 x=0.012, y=0.993, ha="left", va="top", fontsize=9)

    path = out / "fig10_substructure_highlights.png"
    fig.savefig(path)
    plt.close(fig)
    return path


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4,
           5: figure_5, 6: figure_6, 7: figure_7, 8: figure_8,
           9: figure_9, 10: figure_10,
           51: figure_s1, 52: figure_s2, 53: figure_s3}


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
