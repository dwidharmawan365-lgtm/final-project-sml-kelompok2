"""Generate all five publication-grade 600 DPI figures (Fig. 1 - Fig. 5) from all_runs_5seeds_L4.csv."""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def setup_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


COLORS = {
    "Global_Freq": "#6C757D",
    "VolWeight_SinglePass": "#E07A5F",
    "Uniform": "#3D5A80",
    "FPOAP_g1.5": "#0D7377",
    "Keep_All_Observed": "#2A9D8F",
    "Full_Unpruned": "#22223B",
}
MARKERS = {
    "Global_Freq": "s",
    "VolWeight_SinglePass": "^",
    "Uniform": "o",
    "FPOAP_g1.5": "D",
    "Keep_All_Observed": "P",
    "Full_Unpruned": "*",
}
LABELS = {
    "Global_Freq": "Global-Freq",
    "VolWeight_SinglePass": "Vol-Weighted Single-Pass",
    "Uniform": "Uniform",
    "FPOAP_g1.5": "FPOAP (γ=1.5)",
    "Keep_All_Observed": "Keep-All-Observed (9.9k)",
    "Full_Unpruned": "Full Unpruned (250k)",
}


def plot_fig1_pipeline(out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 7.8), dpi=600)
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    neutral_fill, neutral_edge, neutral_text = "#F8F9FA", "#495057", "#212529"
    hl_fill, hl_edge, hl_text = "#E6F4F1", "#0D7377", "#102A43"

    stages = [
        {
            "title": "1. Input & Corpus Preparation",
            "lines": [
                "• NusaX train splits (10 regional languages)",
                r"• mDeBERTa-v3-base ($|V_{\mathrm{spec}}| = 422$)",
                r"• Budgets: $K \in \{2\mathrm{k},\; 5\mathrm{k},\; 8\mathrm{k}\}$",
            ],
            "highlight": False,
            "arrow_label": "Extract",
        },
        {
            "title": "2. Fertility & Candidate Extraction",
            "lines": [
                r"• Baseline subword fertility ($F_l$)",
                r"• Observed candidates ($|V_{\mathrm{obs}}| = 9{,}496$)",
                r"• Descending $F_l$ language order",
            ],
            "highlight": False,
            "arrow_label": "Allocate",
        },
        {
            "title": "3. FPOAP Iterative Allocation (Algorithm 1)",
            "lines": [
                r"• Fertility-weighted quotas ($\gamma = 1.5$ default)",
                "• Cross-lingual subword deduplication",
                r"• Log sharing multiplier ($\eta_K$)",
            ],
            "highlight": True,
            "arrow_label": "Finalize",
        },
        {
            "title": "4. Pruned Vocabulary Set",
            "lines": [
                r"• Exact budget constraint ($|V_{\mathrm{pruned}}| = K$)",
                r"• $V_{\mathrm{spec}} \cup$ selected regional subwords",
                "• Sorted original token IDs",
            ],
            "highlight": False,
            "arrow_label": "Slice & Remap",
        },
        {
            "title": "5. Post-Hoc Embedding Surgery",
            "lines": [
                r"• Slice embedding rows ($251\mathrm{k} \rightarrow K$)",
                "• Remap spm.model & tokenizer IDs",
                "• Zero MLM retraining",
            ],
            "highlight": False,
            "arrow_label": "Fine-Tune & Audit",
        },
        {
            "title": "6. Fine-Tuning & Evaluation",
            "lines": [
                "• Joint NusaX fine-tuning (5 random seeds)",
                "• Macro-F1, Fairness Gap, VRAM & latency",
                r"• Post-fertility, [UNK] rate & Jaccard $d_J$",
            ],
            "highlight": False,
            "arrow_label": None,
        },
    ]

    box_x, box_w, box_h, gap, top_y = 0.20, 4.65, 0.90, 0.40, 7.60
    box_coords = []
    for i, st in enumerate(stages):
        y_top = top_y - i * (box_h + gap)
        y_bot = y_top - box_h
        box_coords.append((box_x, y_bot, box_w, box_h))
        fill = hl_fill if st["highlight"] else neutral_fill
        edge = hl_edge if st["highlight"] else neutral_edge
        lw = 2.0 if st["highlight"] else 1.2
        tcol = hl_text if st["highlight"] else neutral_text

        ax.add_patch(
            FancyBboxPatch(
                (box_x, y_bot),
                box_w,
                box_h,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor=fill,
                edgecolor=edge,
                linewidth=lw,
                zorder=2,
            )
        )
        ax.text(box_x + 0.16, y_top - 0.17, st["title"], fontsize=9.4, fontweight="bold", color=tcol, ha="left", va="center", zorder=3)
        for j, line in enumerate(st["lines"]):
            ax.text(box_x + 0.20, y_top - 0.39 - j * 0.195, line, fontsize=8.6, color=tcol, ha="left", va="center", zorder=3)

        if st["arrow_label"] is not None:
            acol = hl_edge if (i in (1, 2)) else neutral_edge
            alw = 1.5 if (i in (1, 2)) else 1.2
            cx = box_x + box_w / 2.0
            ax.add_patch(
                FancyArrowPatch(
                    (cx, y_bot),
                    (cx, y_bot - gap),
                    arrowstyle="-|>,head_length=5.5,head_width=3.2",
                    color=acol,
                    linewidth=alw,
                    zorder=1,
                )
            )
            ax.text(
                cx + 0.10,
                y_bot - gap / 2.0,
                st["arrow_label"],
                fontsize=8.3,
                style="italic",
                color=acol,
                ha="left",
                va="center",
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"),
                zorder=3,
            )

    _, s3_bot, _, s3_h = box_coords[2]
    s3_mid = s3_bot + s3_h / 2.0
    loop_x, loop_w, loop_h = 5.40, 2.00, 0.78
    loop_bot = s3_mid - loop_h / 2.0
    ax.add_patch(
        FancyBboxPatch(
            (loop_x, loop_bot),
            loop_w,
            loop_h,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="#FFFFFF",
            edgecolor=hl_edge,
            linewidth=1.4,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
    )
    loop_cx = loop_x + loop_w / 2.0
    ax.text(loop_cx, loop_bot + loop_h - 0.18, "Iterative Recovery", fontsize=8.8, fontweight="bold", color=hl_edge, ha="center", va="center", zorder=3)
    ax.text(loop_cx, loop_bot + loop_h - 0.42, r"Repeat until $|V_{\mathrm{pruned}}| = K$", fontsize=7.9, color=hl_edge, ha="center", va="center", zorder=3)
    ax.text(loop_cx, loop_bot + loop_h - 0.62, "Reclaim residual slots", fontsize=7.9, color=hl_edge, ha="center", va="center", zorder=3)
    ax.add_patch(FancyArrowPatch((box_x + box_w, s3_mid + 0.16), (loop_x, s3_mid + 0.16), arrowstyle="-|>,head_length=5.5,head_width=3.2", color=hl_edge, linewidth=1.4, zorder=2))
    ax.add_patch(FancyArrowPatch((loop_x, s3_mid - 0.16), (box_x + box_w, s3_mid - 0.16), arrowstyle="-|>,head_length=5.5,head_width=3.2", color=hl_edge, linewidth=1.4, zorder=2))

    out = os.path.join(out_dir, "fig1_fpoap_pipeline.png")
    plt.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print("Saved:", out)


def main(input_csv: str, output_dir: str) -> None:
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    plot_fig1_pipeline(output_dir)

    if not os.path.exists(input_csv):
        print(f"[INFO] {input_csv} not found; generated Fig. 1 only.")
        return

    df_all = pd.read_csv(input_csv)
    agg = df_all.groupby(["Budget_K", "Method"], as_index=False).agg(
        f1_mean=("Test_MacroF1", "mean"),
        f1_std=("Test_MacroF1", "std"),
        gap_mean=("Seed_Fairness_Gap", "mean"),
        gap_std=("Seed_Fairness_Gap", "std"),
        emb_m=("Emb_Params_M", "first"),
        eta=("Eta_K", "first"),
    )

    main_methods = ["Full_Unpruned", "Keep_All_Observed", "Global_Freq", "VolWeight_SinglePass", "Uniform", "FPOAP_g1.5"]
    main_df = agg[agg["Method"].isin(main_methods)].copy().sort_values("emb_m")

    pareto_pts = []
    best_f1 = -1.0
    for _, row in main_df.sort_values(["emb_m", "f1_mean"], ascending=[True, False]).iterrows():
        if row["f1_mean"] > best_f1:
            pareto_pts.append(row)
            best_f1 = row["f1_mean"]

    x_positions = {2000: 0, 5000: 1, 8000: 2, 9918: 3}
    dodges = {"Global_Freq": -0.21, "VolWeight_SinglePass": -0.07, "Uniform": +0.07, "FPOAP_g1.5": +0.21}
    full_f1 = agg[agg["Method"] == "Full_Unpruned"]["f1_mean"].values[0]
    full_sd = agg[agg["Method"] == "Full_Unpruned"]["f1_std"].values[0]
    r_keep = agg[agg["Method"] == "Keep_All_Observed"].iloc[0]

    # Figure 2: Macro-F1
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=600)
    ax.axhline(full_f1, color=COLORS["Full_Unpruned"], linestyle="--", linewidth=1.3, label=f"Full Unpruned ({full_f1:.2f}% ± {full_sd:.2f}%)")
    ax.axhspan(full_f1 - full_sd, full_f1 + full_sd, color=COLORS["Full_Unpruned"], alpha=0.07)
    for m in ["Global_Freq", "VolWeight_SinglePass", "Uniform", "FPOAP_g1.5"]:
        xs, ys, es = [], [], []
        for k in [2000, 5000, 8000]:
            r = agg[(agg["Budget_K"] == k) & (agg["Method"] == m)].iloc[0]
            xs.append(x_positions[k] + dodges[m])
            ys.append(r["f1_mean"])
            es.append(r["f1_std"])
        ax.errorbar(xs, ys, yerr=es, fmt=MARKERS[m], color=COLORS[m], markersize=7.5 if m == "FPOAP_g1.5" else 6.8, capsize=3.5, elinewidth=1.4, capthick=1.3, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", label=LABELS[m], zorder=4)
    ax.errorbar([3.0], [r_keep["f1_mean"]], yerr=[r_keep["f1_std"]], fmt=MARKERS["Keep_All_Observed"], color=COLORS["Keep_All_Observed"], markersize=8.5, capsize=4, elinewidth=1.6, capthick=1.4, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", label=LABELS["Keep_All_Observed"], zorder=5)
    for sep in [0.5, 1.5, 2.5]:
        ax.axvline(sep, color="#E9ECEF", linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate("FPOAP 76.66% vs.\nUniform 76.61% (n.s.)", xy=(0.21, 76.66), xytext=(0.18, 73.75), fontsize=8.2, color="#102A43", fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["FPOAP_g1.5"], lw=1.1), bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CED4DA", lw=0.8))
    ax.annotate("Keep-All-Obs: 79.45%\n(-0.35 vs. Full, p_Holm=0.066)", xy=(3.0, r_keep["f1_mean"]), xytext=(2.42, 81.15), fontsize=8.0, color="#102A43", ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["Keep_All_Observed"], lw=1.1), bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CED4DA", lw=0.8))
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["K = 2k\n(1.54M Emb)", "K = 5k\n(3.84M Emb)", "K = 8k\n(6.14M Emb)", "Keep-All-Obs\n(9.9k, 7.62M)"], fontsize=9.2)
    ax.set_ylabel("Aggregate Test Macro-F1 (%)", fontsize=10, fontweight="bold")
    ax.set_title("Aggregate Test Macro-F1 Across Vocabulary Budgets (5 Seeds, L4)", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylim(72.8, 82.2)
    ax.set_xlim(-0.48, 3.45)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95, ncol=2)
    plt.tight_layout()
    out2 = os.path.join(output_dir, "fig2_macro_f1_clean422_L4.png")
    plt.savefig(out2, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out2)

    # Figure 3: Fairness Gap
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=600)
    full_gap = agg[agg["Method"] == "Full_Unpruned"]["gap_mean"].values[0]
    ax.axhline(full_gap, color=COLORS["Full_Unpruned"], linestyle="--", linewidth=1.3, label=f"Full Unpruned ({full_gap:.2f}%)")
    for m in ["Global_Freq", "VolWeight_SinglePass", "Uniform", "FPOAP_g1.5"]:
        xs, ys, es = [], [], []
        for k in [2000, 5000, 8000]:
            r = agg[(agg["Budget_K"] == k) & (agg["Method"] == m)].iloc[0]
            xs.append(x_positions[k] + dodges[m])
            ys.append(r["gap_mean"])
            es.append(r["gap_std"])
        ax.errorbar(xs, ys, yerr=es, fmt=MARKERS[m], color=COLORS[m], markersize=7.5 if m == "FPOAP_g1.5" else 6.8, capsize=3.5, elinewidth=1.4, capthick=1.3, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", label=LABELS[m], zorder=4)
    ax.errorbar([3.0], [r_keep["gap_mean"]], yerr=[r_keep["gap_std"]], fmt=MARKERS["Keep_All_Observed"], color=COLORS["Keep_All_Observed"], markersize=8.5, capsize=4, elinewidth=1.6, capthick=1.4, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", label=LABELS["Keep_All_Observed"], zorder=5)
    for sep in [0.5, 1.5, 2.5]:
        ax.axvline(sep, color="#E9ECEF", linestyle=":", linewidth=1.0, zorder=1)
    ax.annotate("Uniform: 9.99% (FPOAP: 10.44%)\nAll 2k methods tied (p_Holm = 1.0)", xy=(0.07, 9.99), xytext=(0.45, 5.2), fontsize=8.0, color="#102A43", ha="center", arrowprops=dict(arrowstyle="->", color=COLORS["Uniform"], lw=1.1), bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CED4DA", lw=0.8))
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["K = 2k\n(Extreme Scarcity)", "K = 5k\n(Moderate Scarcity)", "K = 8k\n(Near-Saturation)", "Keep-All-Obs\n(9.9k, No Drop)"], fontsize=9.2)
    ax.set_ylabel("Best-to-Worst Fairness Gap (%) ↓", fontsize=10, fontweight="bold")
    ax.set_title("Cross-Lingual Fairness Gap Across Budgets (Mean of Per-Seed Gaps)", fontsize=10.8, fontweight="bold", pad=10)
    ax.set_ylim(3.5, 20.5)
    ax.set_xlim(-0.48, 3.45)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95, ncol=2)
    plt.tight_layout()
    out3 = os.path.join(output_dir, "fig3_fairness_gap_clean422_L4.png")
    plt.savefig(out3, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out3)

    # Figure 4: True Pareto Frontier
    fig, ax1 = plt.subplots(figsize=(6.8, 4.4), dpi=600)
    for m in ["Global_Freq", "VolWeight_SinglePass", "Uniform", "FPOAP_g1.5", "Keep_All_Observed", "Full_Unpruned"]:
        sub = main_df[main_df["Method"] == m]
        ax1.scatter(sub["emb_m"], sub["f1_mean"], color=COLORS[m], marker=MARKERS[m], s=105 if m in ("Full_Unpruned", "Keep_All_Observed", "FPOAP_g1.5") else 70, edgecolors="white", linewidths=0.7, label=LABELS[m], zorder=4 if m != "FPOAP_g1.5" else 5)
    ax1.plot([r["emb_m"] for r in pareto_pts], [r["f1_mean"] for r in pareto_pts], linestyle="--", color="#2B2D42", linewidth=1.4, alpha=0.85, zorder=3, label="True Pareto Frontier")
    ax1.annotate("FPOAP 2k\n(1.54M, 76.66%)", xy=(1.54, 76.66), xytext=(2.0, 75.50), fontsize=8.3, color=COLORS["FPOAP_g1.5"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=COLORS["FPOAP_g1.5"], lw=1.0))
    ax1.annotate("Global-Freq / Vol-W 5k\n(3.84M, 78.69%)", xy=(3.84, 78.69), xytext=(6.0, 77.35), fontsize=8.3, color="#495057", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#495057", lw=1.0))
    ax1.annotate("Keep-All-Obs\n(7.62M, 79.45%)", xy=(7.62, 79.45), xytext=(14.0, 79.05), fontsize=8.3, color=COLORS["Keep_All_Observed"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=COLORS["Keep_All_Observed"], lw=1.0))
    ax1.annotate(f"Full Unpruned\n(192.77M, {full_f1:.2f}%)", xy=(192.77, full_f1), xytext=(42.0, 80.15), fontsize=8.3, color=COLORS["Full_Unpruned"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=COLORS["Full_Unpruned"], lw=1.0))
    ax1.set_xscale("log")
    ax1.set_xlim(1.1, 310)
    ax1.set_ylim(75.0, 80.8)
    ax1.set_xlabel("Embedding Parameters (Millions, Log Scale)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Aggregate Test Macro-F1 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Embedding Compression vs. Accuracy (True Pareto Frontier)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, which="major", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    out4 = os.path.join(output_dir, "fig4_pareto_clean422_L4.png")
    plt.savefig(out4, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out4)

    # Figure 5: Controlled Ablations at K = 5k
    fig, ax2 = plt.subplots(figsize=(6.8, 4.2), dpi=600)
    abl_methods = [
        ("Abl_SinglePass_Fair", "Single-Pass (Fair Fill)"),
        ("Abl_Order_Rand", "Order: Random"),
        ("Abl_FPOAP_g1.0", "Exponent γ = 1.0"),
        ("Abl_FPOAP_g2.0", "Exponent γ = 2.0"),
        ("Abl_Order_Asc", "Order: Ascending"),
        ("FPOAP_g1.5", "FPOAP (γ=1.5, Desc)"),
    ]
    abl_rows = []
    for m_code, m_lbl in abl_methods:
        r = agg[(agg["Budget_K"] == 5000) & (agg["Method"] == m_code)].iloc[0]
        abl_rows.append((m_code, m_lbl, r["f1_mean"], r["f1_std"], float(r["eta"])))
    abl_rows.sort(key=lambda x: x[2])
    y_pos = np.arange(len(abl_rows))
    bar_colors = [COLORS["FPOAP_g1.5"] if r[0] == "FPOAP_g1.5" else ("#E07A5F" if r[0] == "Abl_SinglePass_Fair" else "#74A9CF") for r in abl_rows]
    ax2.barh(y_pos, [r[2] for r in abl_rows], xerr=[r[3] for r in abl_rows], color=bar_colors, edgecolor="white", height=0.58, error_kw=dict(ecolor="#212529", lw=1.3, capsize=3.5), zorder=3)
    fpoap5_val = agg[(agg["Budget_K"] == 5000) & (agg["Method"] == "FPOAP_g1.5")]["f1_mean"].values[0]
    ax2.axvline(fpoap5_val, color=COLORS["FPOAP_g1.5"], linestyle=":", linewidth=1.3, zorder=2)
    for idx, (m_code, _, mean_v, std_v, eta_v) in enumerate(abl_rows):
        ax2.text(mean_v + std_v + 0.12, idx, f"{mean_v:.2f}% (η={eta_v:.2f}×)", va="center", ha="left", fontsize=8.6, fontweight="bold" if m_code == "FPOAP_g1.5" else "normal", color="#102A43")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[1] for r in abl_rows], fontsize=9.2)
    ax2.set_xlim(75.5, 81.9)
    ax2.set_xlabel("Test Macro-F1 (%) at K = 5k (all diffs n.s., p_Holm = 1.0)", fontsize=9.6, fontweight="bold")
    ax2.set_title("Controlled Ablations & Sharing Multiplier at K = 5k (5 Seeds, L4)", fontsize=10.6, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    plt.tight_layout()
    out5 = os.path.join(output_dir, "fig5_ablation_clean422_L4.png")
    plt.savefig(out5, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 600 DPI paper figures (Fig. 1 - Fig. 5).")
    parser.add_argument("--input_csv", default="results/all_runs_5seeds_L4.csv")
    parser.add_argument("--output_dir", default="results/figures")
    args = parser.parse_args()
    main(args.input_csv, args.output_dir)
