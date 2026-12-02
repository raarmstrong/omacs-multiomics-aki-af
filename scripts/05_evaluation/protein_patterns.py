# --------------------------------------------------------------------------------------------------
# scripts/05_evaluation/protein_patterns.py
#
# Level or response: for each protein, whether AKI cases and controls differ before surgery, after surgery and
# in perioperative change, with how often each timepoint's models select it; the protein sets (best model,
# figure, Mendelian randomisation); and the scatter of preoperative vs postoperative selection, coloured and
# sized by delta selection (MARK_PATTERNS=1 also gives each case-control pattern its own marker shape).
#
# Reads:  surgery_response_prot/ (<outcome>_{baseline_comparison,postop_comparison,differential_delta}.csv),
#         models_prot/feature_consistency_*
# Writes: protein_patterns_kidneyinj.csv, protein_patterns_scatter_kidneyinj.png (and .tiff, 600 dpi)
# Step:   protein_patterns (run_all.py)
# --------------------------------------------------------------------------------------------------

# Level or response: for each protein, whether AKI cases and controls differ before surgery, after surgery and
# in perioperative change (response_prot.py), and how often each timepoint's models select it
# (models_prot.py; selection comes before the classifier, so it depends on timepoint and k only).
#
# A postoperative level is the preoperative level plus the response to surgery, so the patterns are:
#   pre-existing and amplified   differs before surgery, after surgery and in change
#   response                     differs after surgery and in change, not before
#   pre-existing                 differs before and after surgery, not in change
#   postoperative level only     differs after surgery only
#   preoperative only            differs before surgery only
# ("differs" = FDR < 0.05 in the case-control tests, adjusted as in response_prot.py)
#
# Protein sets (columns of the table):
#   in_best_model  selected in more than half the folds of a headline AKI model, at that model's k (HEADLINE_MODELS)
#   in_figure      differs in change, or selected in at least half of the models at any timepoint at k = FIGURE_K
#   mr_set         differs in change, or in_best_model: the proteins taken forward to Mendelian randomisation
#
# Writes, in the results root:
#   protein_patterns_kidneyinj.csv          one row per protein (Supplementary Table: proteins)
#   protein_patterns_scatter_kidneyinj.png  selection before vs after surgery, sized by 'delta' selection and
#                                           coloured by pattern (Figure 7); also a 600 dpi .tiff

import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from omacs_data_loader import output_path, get_cv_strategy, olink_names, prot_file, RF, HEADLINE_MODELS

OUTCOME = "kidneyinj"
FIGURE_K = 10
FDR = 0.05
TIFF_DPI = 600  # PNG at 300 dpi, as the other figures

PATTERNS = ["pre-existing and amplified", "response", "change only", "pre-existing", "postoperative level only",
            "preoperative only", ""]
# Figure legend text and colours (colour-blind safe: Dark2)
LEGEND = {
    "pre-existing and amplified": ("Higher before surgery and rising further", "#7570b3"),
    "response": ("Response to surgery only", "#d95f02"),
    "change only": ("Change only", "#e7298a"),
    "pre-existing": ("Higher before and after surgery, not in change", "#1b9e77"),
    "postoperative level only": ("Postoperative level only", "#666666"),
    "preoperative only": ("Preoperative only", "#a6761d"),
    "": ("No case-control difference", "#bbbbbb"),
}


# Figure 7 marker shapes by pattern, if MARK_PATTERNS=1 (off by default: the quadrants already show the patterns)
MARKERS = {"pre-existing and amplified": "s", "response": "o", "change only": "o", "pre-existing": "D",
           "postoperative level only": "v", "preoperative only": "^", "": "o"}


def pattern(pre, post, change):
    if change and post and pre:
        return "pre-existing and amplified"
    if change and post:
        return "response"
    if change:
        return "change only"
    if pre and post:
        return "pre-existing"
    if post:
        return "postoperative level only"
    if pre:
        return "preoperative only"
    return ""


def protein_table():
    g = output_path("surgery_response_prot")
    pre = pd.read_csv(os.path.join(g, f"{OUTCOME}_baseline_comparison.csv")).set_index("feature")
    post = pd.read_csv(os.path.join(g, f"{OUTCOME}_postop_comparison.csv")).set_index("feature")
    change = pd.read_csv(os.path.join(g, f"{OUTCOME}_differential_delta.csv")).set_index("protein")
    t = pd.DataFrame({
        "diff_preop": pre["difference"], "p_adj_preop": pre["p_adj"],
        "diff_postop": post["difference"], "p_adj_postop": post["p_adj"],
        "diff_in_change": change["diff_in_deltas"], "p_adj_change": change["p_adj"],
    })
    t = t[t.index.isin(change.index)]  # proteins only (the timepoint tables also hold creatinine)

    names, n_folds = olink_names(), get_cv_strategy().get_n_splits()
    k_values = sorted({FIGURE_K} | {h["k"] for h in HEADLINE_MODELS[OUTCOME]})
    for k in k_values:
        for tp in ["bl", "24hr", "delta"]:
            f = prot_file("feature_consistency", "Combined", RF, OUTCOME, tp, k)
            if os.path.exists(f):
                c = pd.read_csv(f, index_col=0)["count"] / n_folds
                c.index = [names.get(i, i) for i in c.index]
                t[f"selected_k{k}_{tp}"] = c
    t = t.fillna({c: 0.0 for c in t.columns if c.startswith("selected")})

    t["pattern"] = [pattern(r.p_adj_preop < FDR, r.p_adj_postop < FDR, r.p_adj_change < FDR) for r in t.itertuples()]
    best = [f"selected_k{h['k']}_{h['timepoint']}" for h in HEADLINE_MODELS[OUTCOME]]
    figure_cols = [f"selected_k{FIGURE_K}_{tp}" for tp in ["bl", "24hr", "delta"]]
    change_sig = t["p_adj_change"] < FDR
    t["in_best_model"] = (t[best] > 0.5).any(axis=1)
    t["in_figure"] = change_sig | (t[figure_cols] >= 0.5).any(axis=1)
    t["mr_set"] = change_sig | t["in_best_model"]
    t["_o"] = t["pattern"].map(PATTERNS.index)
    return t.sort_values(["_o", "p_adj_change"]).drop(columns="_o")


def place_labels(x, y, r, names, char_w=0.0135, h=0.032):
    """Label positions (data units) that overlap no bubble and no other label: right of the point if free,
    otherwise left, above, below, then further up or down on the right. r = bubble radii in data units.
    Returns {index: (x, y, moved)}."""
    boxes, out = [], {}
    def free(x0, y0, w):
        if any(not (x0 + w <= bx or bx + bw <= x0 or y0 + h / 2 <= by - h / 2 or by + h / 2 <= y0 - h / 2)
               for bx, by, bw in boxes):
            return False
        return all((max(x0 - px, 0, px - (x0 + w)) ** 2 + max(abs(y0 - py) - h / 2, 0) ** 2) >= pr ** 2
                   for px, py, pr in zip(x, y, r))
    for i in np.argsort(-y):
        w, gap = char_w * len(names[i]), r[i] + 0.012
        candidates = [(x[i] + gap, y[i]), (x[i] - gap - w, y[i]), (x[i] - w / 2, y[i] + gap + h / 2),
                      (x[i] - w / 2, y[i] - gap - h / 2)]
        candidates += [(x[i] + gap, y[i] + s * h) for n in range(1, 6) for s in (n, -n)]
        j = next((j for j, c in enumerate(candidates) if free(c[0], c[1], w)), 0)
        lx, ly = candidates[j]
        boxes.append((lx, ly, w))
        out[i] = (lx, ly, j >= 4)  # True: moved away from the point, so it gets a leader line
    return out


def scatter(t, png, mark_patterns=None):
    """Figure 7 in the style of the original consistency figure (selection_consistency.py): preoperative vs
    postoperative selection, colour and size by 'delta' selection, quadrant names, bold labels beside the points. Selection at k = FIGURE_K for all three timepoints.
    mark_patterns: marker shape by case-control pattern (default off; MARK_PATTERNS=1 turns it on)."""
    if mark_patterns is None:
        mark_patterns = os.environ.get("MARK_PATTERNS", "0") not in ("", "0")
    d = t[t["in_figure"]]
    bl, post, dl = (d[f"selected_k{FIGURE_K}_{tp}"].to_numpy() for tp in ["bl", "24hr", "delta"])
    rng = np.random.RandomState(int(os.environ.get("JITTER_SEED", 42)))
    x = bl + rng.normal(0, 0.015, len(d))
    y = post + rng.normal(0, 0.015, len(d))
    size = 40 + 400 * dl ** 2  # as the original (delta^2 x 400), plus a floor so rarely selected proteins show
    names = list(d.index)

    fig, ax = plt.subplots(figsize=(12, 9))
    shapes = MARKERS if mark_patterns else {}
    groups = [(p, d["pattern"].to_numpy() == p) for p in PATTERNS] if mark_patterns else [("", np.ones(len(d), bool))]
    for p, m in groups:
        if m.any():
            sc = ax.scatter(x[m], y[m], s=size[m], c=dl[m], cmap="Blues", vmin=0, vmax=1, alpha=0.75,
                            marker=shapes.get(p, "o"), edgecolors="grey", linewidth=0.5)
    cbar = fig.colorbar(sc)
    cbar.set_label("Delta selection proportion", rotation=270, labelpad=30)

    # Labels next to their points, avoiding other points and labels
    radius = np.sqrt(size) / 2 / 420  # marker radius in data units on these axes
    for i, (lx, ly, moved) in place_labels(x, y, radius, names, char_w=0.0125, h=0.03).items():
        ax.annotate(names[i], (x[i], y[i]), xytext=(lx, ly), textcoords="data", fontsize=8, fontweight="bold",
                    va="center", ha="left", zorder=10,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.5) if moved else None)

    for tx, ty, label in [(0.1, 0.85, "Postoperative"), (0.8, 0.85, "All timepoints"), (0.1, 0.15, "Delta only"),
                          (0.8, 0.15, "Preoperative")]:
        ax.text(tx, ty, label, fontsize=11, color="darkgrey", alpha=0.6, fontweight="bold")
    ax.set_xlabel(f"Preoperative selection proportion", fontsize=12)
    ax.set_ylabel(f"Postoperative selection proportion", fontsize=12)
    ax.set_xlim(-0.1, 1.2)
    ax.set_ylim(-0.1, 1.2)
    ax.grid(True, linestyle="--", alpha=0.2)
    ax.axhline(0.5, color="black", lw=0.5, alpha=0.2)
    ax.axvline(0.5, color="black", lw=0.5, alpha=0.2)

    extra = {"bbox_inches": "tight"}
    if mark_patterns:
        handles = [plt.Line2D([], [], marker=MARKERS[p], linestyle="", markersize=8, markerfacecolor="lightgrey",
                              markeredgecolor="grey", label=LEGEND[p][0]) for p in PATTERNS if (d["pattern"] == p).any()]
        leg = ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.47, 0.33), fontsize=9, frameon=False,
                        title="Case-control difference", title_fontsize=9)
        extra["bbox_extra_artists"] = [leg]
    fig.savefig(png, dpi=300, **extra)
    try:  # TIFF for journals: drawn at TIFF_DPI, RGB, LZW-compressed (as volcano_combined.py)
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=TIFF_DPI, **extra)
        buf.seek(0)
        Image.open(buf).convert("RGB").save(png[:-4] + ".tiff", compression="tiff_lzw", dpi=(TIFF_DPI, TIFF_DPI))
    except ImportError:
        print("Pillow not installed: TIFF not written")
    plt.close(fig)


def main():
    t = protein_table()
    out = output_path(f"protein_patterns_{OUTCOME}.csv")
    t.to_csv(out, index_label="protein")
    for p in PATTERNS[:-1]:
        members = t.index[t["pattern"] == p]
        if len(members):
            print(f"{p} ({len(members)}): {', '.join(members)}")
    print(f"In a best model ({int(t['in_best_model'].sum())}): {', '.join(t.index[t['in_best_model']])}")
    print(f"In the figure ({int(t['in_figure'].sum())}): {', '.join(t.index[t['in_figure']])}")
    print(f"MR set ({int(t['mr_set'].sum())}): {', '.join(t.index[t['mr_set']])}")
    print(f"Saved to {out}")
    png = output_path(f"protein_patterns_scatter_{OUTCOME}.png")
    scatter(t, png)
    print(f"Figure saved to {png}")


if __name__ == "__main__":
    main()
