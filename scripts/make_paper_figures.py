"""Generate all 6 publication-grade 2-panel vector PDF figures from outputs/v2_rigorous.

Readability & Typography Guarantees:
  - pdf.fonttype = 42, ps.fonttype = 42 (100% selectable TrueType text, zero rasterization)
  - Maximum 2 panels (1x2) per figure at figsize=(7.15, 3.15) (~1.0x textwidth in LaTeX)
  - Every single text span (ticks, labels, legends, annotations) >= 8.2 pt
  - Consistent global Okabe-Ito color encoding across all figures
  - Legends placed outside/above plotting data or in open whitespace (never obscuring curves)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent Global Okabe-Ito Colorblind-Safe Encoding
C_PFN = "#0072B2"     # TabPFN-v2 (blue)
C_ICL = "#D55E00"     # TabICLv2 (vermilion)
C_SAE = "#E69F00"     # BatchTopK / Active SAE (amber)
C_LIN = "#009E73"     # Linear / TopK-PCA / PCA-k / Mean-Diff (bluish green)
C_QR = "#CC79A7"      # Bidirectional SAE-QR-Proj (reddish purple)
C_COS = "#882255"     # Alignment cosine / accent wine
C_RAW = "#56B4E9"     # Secondary feature / TopK SAE (sky blue)
C_RAND = "#7F7F7F"    # Random / Null baseline (gray)

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
    }
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def make_fig1(out_dir: Path, v2_dir: Path) -> None:
    """Figure 2 in PDF: Intrinsic Spectral Dispersion & Fixed-Mean Self-Repair Dissociation."""
    rq3 = _read_json(v2_dir / "rq3" / "rq3_v2_results.json")
    rq2 = _read_json(v2_dir / "rq2" / "rq2_v2_results.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.25))

    pfn_layers = ["L0", "L2", "L5", "L8", "L11"]
    icl_layers = ["ROW", "ICL_L1", "ICL_L5", "ICL_L9", "ICL_L11"]
    stage_labels = ["L0 /\nROW", "L2 /\nICL-1", "L5 /\nICL-5", "L8 /\nICL-9", "L11 /\nICL-11"]
    x = np.arange(5)

    g_full = rq3["intrinsic_geometry_full_2000_tables"]
    pfn_erank = [g_full["tabpfn_v2"][l]["erank"] for l in pfn_layers]
    pfn_pr = [g_full["tabpfn_v2"][l]["participation_ratio"] for l in pfn_layers]
    icl_erank = [g_full["tabicl_v2"][l]["erank"] for l in icl_layers]
    icl_pr = [g_full["tabicl_v2"][l]["participation_ratio"] for l in icl_layers]

    ax1.plot(x, icl_erank, marker="o", color=C_ICL, lw=2.1, ms=4.8, label="TabICLv2 eRank")
    ax1.plot(x, icl_pr, marker="s", ls="--", color=C_ICL, lw=1.7, ms=4.2, alpha=0.82, label="TabICLv2 PR")
    ax1.plot(x, pfn_erank, marker="o", color=C_PFN, lw=2.1, ms=4.8, label="TabPFN-v2 eRank")
    ax1.plot(x, pfn_pr, marker="s", ls="--", color=C_PFN, lw=1.7, ms=4.2, alpha=0.82, label="TabPFN-v2 PR")

    ax1.annotate(
        f"Peak: {icl_erank[2]:.1f}\n(PR={icl_pr[2]:.1f})",
        (2, icl_erank[2]),
        xytext=(0.75, 67.0),
        ha="center",
        fontsize=8.2,
        color=C_ICL,
        arrowprops=dict(arrowstyle="->", color=C_ICL, lw=0.8),
    )
    ax1.annotate(
        f"ICL-9 Funnel:\neRank={icl_erank[3]:.1f}, PR={icl_pr[3]:.1f}",
        (3, icl_pr[3]),
        xytext=(2.55, 25.0),
        ha="center",
        fontsize=8.2,
        color="#7A3E00",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#7A3E00", lw=0.8),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels)
    ax1.set_ylabel("Effective Rank (eRank) & PR")
    ax1.set_ylim(0, 88)
    ax1.set_title("(a) Intrinsic Spectral Dispersion", pad=35)
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=1.0, handletextpad=0.4,
    )

    # Panel (b): Fixed training-mean self-repair dissociation
    sr = rq2["rq2_self_repair"]
    pfn_clean = next(r["clean_auc"] for r in sr if r["model"] == "tabpfn_v2")

    def _sr_series(model: str, layers: list[str], cond: str) -> tuple[list[float], list[float], list[float]]:
        ys, lo, hi = [], [], []
        for l in layers:
            rec = next(r for r in sr if r["model"] == model and r["layer"] == l and r["condition"] == cond)
            y = float(rec["ablated_auc"])
            c0, c1 = rec["ablated_auc_ci95"]
            ys.append(y)
            lo.append(max(0.0, y - c0))
            hi.append(max(0.0, c1 - y))
        return ys, lo, hi

    y_qt, lo_qt, hi_qt = _sr_series("tabpfn_v2", pfn_layers, "query_fixed_mean")
    y_qf, lo_qf, hi_qf = _sr_series("tabpfn_v2", pfn_layers, "query_features_fixed_mean")
    y_ic, lo_ic, hi_ic = _sr_series("tabicl_v2", icl_layers, "query_fixed_mean")

    ax2.axvspan(-0.2, 3.15, color="#EBF4FA", alpha=0.55, zorder=0)
    ax2.axhline(pfn_clean, color="#333333", ls=":", lw=1.1, label=f"Clean ({pfn_clean:.2f})")
    ax2.errorbar(x, y_qt, yerr=[lo_qt, hi_qt], marker="o", color=C_PFN, lw=2.1, ms=4.6, capsize=2.4, label="PFN Target (-1)")
    ax2.errorbar(x, y_qf, yerr=[lo_qf, hi_qf], marker="D", color=C_LIN, lw=2.0, ms=4.2, capsize=2.4, label="PFN Feat. Cells")
    ax2.errorbar(x, y_ic, yerr=[lo_ic, hi_ic], marker="X", ls="--", color=C_ICL, lw=1.8, ms=4.8, capsize=2.2, label="TabICLv2 Row")

    ax2.text(1.45, 0.855, "L0-L8 Self-Repaired\n(0.00 drop)", ha="center", fontsize=8.2, color=C_PFN)
    ax2.text(2.75, 0.545, "TabICLv2: 0.500", ha="center", fontsize=8.2, color=C_ICL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(stage_labels)
    ax2.set_ylabel("Held-Out AUROC (95% CI)")
    ax2.set_ylim(0.43, 1.03)
    ax2.set_title("(b) Self-Repair Double Dissociation", pad=35)
    ax2.grid(True, alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig1_geometry_and_self_repair.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(out_dir: Path, v2_dir: Path) -> None:
    """Figure 1 in PDF: RQ1 Pairwise Sparse Probing Gap & Feature-Splitting Curve."""
    rq1_rows = _read_csv(v2_dir / "rq1" / "rq1_v2_summary_table.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.25))

    layers_all = [
        ("tabpfn_v2", "L0", "PFN L0"),
        ("tabpfn_v2", "L2", "PFN L2"),
        ("tabpfn_v2", "L5", "PFN L5"),
        ("tabpfn_v2", "L8", "PFN L8"),
        ("tabpfn_v2", "L11", "PFN L11"),
        ("tabicl_v2", "ROW", "ICL ROW"),
        ("tabicl_v2", "ICL_L1", "ICL-1"),
        ("tabicl_v2", "ICL_L5", "ICL-5"),
        ("tabicl_v2", "ICL_L9", "ICL-9"),
        ("tabicl_v2", "ICL_L11", "ICL-11"),
    ]
    diffs, sds, labels = [], [], []
    for m, l, short in layers_all:
        btk = [
            float(r["k1_all14"]) for r in rq1_rows
            if r["model"] == m and r["layer"] == l and r["method"] == "batch_topk"
            and int(r["expansion"]) == 8 and int(r["k"]) == 32
        ]
        tk = float(next(
            r["k1_all14"] for r in rq1_rows
            if r["model"] == m and r["layer"] == l and r["method"] == "topk_pca" and int(r["k"]) == 32
        ))
        diffs.append((float(np.mean(btk)) - tk) * 100.0)
        sds.append(float(np.std(btk, ddof=1)) * 100.0)
        labels.append(short)

    y_pos = np.arange(len(layers_all))
    bar_colors = [C_SAE if d > 0 else C_LIN for d in diffs]
    ax1.axvline(0.0, color="#222222", lw=0.9)
    ax1.axhline(4.5, color="#777777", ls="--", lw=0.75)
    ax1.barh(y_pos, diffs, xerr=sds, height=0.66, color=bar_colors, edgecolor="black", lw=0.45, capsize=2.0)
    ax1.invert_yaxis()
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("1-Sparse AUROC Gap: BTK - TopK-PCA (pp)")
    ax1.set_xlim(-14.5, 6.8)
    ax1.text(-13.8, 2.0, "BTK wins\n(L0 only: +3.8 pp)", fontsize=8.2, color="#9E6200", fontweight="bold")
    ax1.text(0.6, 7.2, "TopK-PCA\nwins 9/10", fontsize=8.2, color="#006B4E", fontweight="bold")
    ax1.set_title("(a) 1-Sparse Gap vs. TopK-PCA", pad=12)
    ax1.grid(True, axis="x", alpha=0.25, lw=0.5)

    # Panel (b): Feature-splitting curve k_p in {1,2,5,10,20,32}
    kp_vals = [1, 2, 5, 10, 20, 32]
    xk = np.arange(len(kp_vals))
    for m, l, col, name_short in [("tabpfn_v2", "L8", C_PFN, "PFN L8"), ("tabicl_v2", "ICL_L5", C_ICL, "ICL-5")]:
        tk = next(r for r in rq1_rows if r["model"] == m and r["layer"] == l and r["method"] == "topk_pca" and int(r["k"]) == 32)
        bt = [r for r in rq1_rows if r["model"] == m and r["layer"] == l and r["method"] == "batch_topk" and int(r["expansion"]) == 8 and int(r["k"]) == 32]
        fl = next(r for r in rq1_rows if r["model"] == m and r["layer"] == l and r["method"] == "full_linear_probe")
        tk_y = np.array([float(tk[f"k{kp}_all14"]) for kp in kp_vals])
        tk_lo = np.array([float(tk[f"k{kp}_all14_ci_lo"]) for kp in kp_vals])
        tk_hi = np.array([float(tk[f"k{kp}_all14_ci_hi"]) for kp in kp_vals])
        bt_y = np.array([np.mean([float(r[f"k{kp}_all14"]) for r in bt]) for kp in kp_vals])
        bt_lo = np.array([np.mean([float(r[f"k{kp}_all14_ci_lo"]) for r in bt]) for kp in kp_vals])
        bt_hi = np.array([np.mean([float(r[f"k{kp}_all14_ci_hi"]) for r in bt]) for kp in kp_vals])
        ax2.plot(xk, tk_y, marker="s", ls="-", color=col, lw=2.0, ms=4.3, label=f"{name_short} TopK-PCA")
        ax2.fill_between(xk, tk_lo, tk_hi, color=col, alpha=0.12)
        ax2.plot(xk, bt_y, marker="o", ls="--", color=col, lw=1.8, ms=4.2, alpha=0.88, label=f"{name_short} BatchTopK")
        ax2.fill_between(xk, bt_lo, bt_hi, color=col, alpha=0.08)
        ax2.axhline(float(fl["k1_all14"]), color=col, ls=":", lw=1.0, alpha=0.75)

    ax2.text(0.1, 0.953, "Full Linear Ceiling (0.92 / 0.94)", fontsize=8.2, color="#333333")
    ax2.set_xticks(xk)
    ax2.set_xticklabels([str(k) for k in kp_vals])
    ax2.set_xlabel("Probing Budget k_p (Active Units)")
    ax2.set_ylabel("Mean AUROC (All 14 Attrs)")
    ax2.set_ylim(0.53, 0.985)
    ax2.set_title("(b) Feature-Splitting Curve", pad=35)
    ax2.grid(True, alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig2_rq1_probing_and_splitting.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(out_dir: Path, v2_dir: Path) -> None:
    """Figure 3 in PDF: PR/k Spectral Regularity & Energy-Matched Single-Unit Ablation."""
    rq2 = _read_json(v2_dir / "rq2" / "rq2_v2_results.json")
    patch = rq2["rq2a_patching"]
    geom_adv = rq2["rq2a_geometry_vs_advantage"]
    abl = rq2["rq2b_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.2))

    # Panel (a): PR/k vs (SAE_LR - PCA_LR) across all 18 non-self-repaired (layer, k) pairs
    valid_btk = [
        r for r in patch
        if r["sae_type"] == "batch_topk" and (r["model"] == "tabicl_v2" or r["layer"] == "L11")
    ]
    xs = np.array([r["patch_pr"] / r["k"] for r in valid_btk])
    ys = np.array([r["lr_diff_sae_minus_pca"] * 100.0 for r in valid_btk])
    pfn_mask = np.array([r["model"] == "tabpfn_v2" for r in valid_btk])
    l9_mask = np.array([r["layer"] == "ICL_L9" for r in valid_btk])
    other_icl = (~pfn_mask) & (~l9_mask)

    ax1.axhline(0.0, color="#333333", ls="--", lw=0.9)
    ax1.axvline(1.0, color="#888888", ls=":", lw=0.9)
    slope, intercept = np.polyfit(xs, ys, 1)
    x_line = np.linspace(0.0, 5.0, 50)
    ax1.plot(x_line, slope * x_line + intercept, color="#444444", ls="-.", lw=1.1, alpha=0.65)

    ax1.scatter(xs[other_icl], ys[other_icl], c=C_ICL, marker="o", s=46, edgecolors="black", linewidths=0.5, label="TabICLv2 (Other)", zorder=3)
    ax1.scatter(xs[l9_mask], ys[l9_mask], c=C_COS, marker="D", s=48, edgecolors="black", linewidths=0.5, label="TabICLv2 ICL-9", zorder=4)
    ax1.scatter(xs[pfn_mask], ys[pfn_mask], c=C_PFN, marker="s", s=46, edgecolors="black", linewidths=0.5, label="TabPFN-v2 L11", zorder=3)

    for r in valid_btk:
        if r["layer"] == "ROW" and r["k"] == 16:
            ax1.annotate(
                "ROW (k=16): +9.9 pp",
                (r["patch_pr"] / r["k"], r["lr_diff_sae_minus_pca"] * 100.0),
                xytext=(1.85, 7.2),
                fontsize=8.2,
                color=C_ICL,
                arrowprops=dict(arrowstyle="->", color=C_ICL, lw=0.75),
            )
        if r["layer"] == "ICL_L9" and r["k"] == 16:
            ax1.annotate(
                "ICL-9 (k=16)\nPR/k = 0.65",
                (r["patch_pr"] / r["k"], r["lr_diff_sae_minus_pca"] * 100.0),
                xytext=(1.75, -2.9),
                fontsize=8.2,
                color=C_COS,
                arrowprops=dict(arrowstyle="->", color=C_COS, lw=0.75),
            )

    ax1.text(
        0.97, 0.23,
        f"Spearman(PR/k) = {geom_adv['spearman_pr_over_k_vs_lr_diff']:+.2f}\nSpearman(eRank/k) = {geom_adv['spearman_erank_over_k_vs_lr_diff']:+.2f}",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.94),
    )
    ax1.set_xlabel("Spectral Dispersion Ratio (PR / k)")
    ax1.set_ylabel("SAE - PCA-k Loss Rec. (pp)")
    ax1.set_xlim(-0.2, 5.2)
    ax1.set_ylim(-3.8, 12.2)
    ax1.set_title("(a) PR/k Governs Patching Gain", pad=35)
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.35,
    )

    # Panel (b): Energy-matched single-unit ablation across 3 readout/late targets
    targets = [
        ("tabpfn_v2_L11", "TabPFN\nL11"),
        ("tabicl_v2_ICL_L9", "TabICLv2\nICL-9"),
        ("tabicl_v2_ICL_L11", "TabICLv2\nICL-11"),
    ]
    xt = np.arange(len(targets))
    w = 0.25
    pca_v = [abl[t]["methods"]["pca"]["mean_abs_delta_nll"] for t, _ in targets]
    sae_v = [abl[t]["methods"]["sae"]["mean_abs_delta_nll"] for t, _ in targets]
    rnd_v = [abl[t]["methods"]["random_sparse_matched"]["mean_abs_delta_nll"] for t, _ in targets]

    ax2.bar(xt - w, pca_v, width=w, color=C_LIN, edgecolor="black", lw=0.45, label="PCA (PC0-led)")
    bars_sae = ax2.bar(xt, sae_v, width=w, color=C_SAE, edgecolor="black", lw=0.45, label="BatchTopK SAE")
    ax2.bar(xt + w, rnd_v, width=w, color=C_RAND, edgecolor="black", lw=0.45, label="Rand. Matched")

    for i, bar in enumerate(bars_sae):
        ratio = sae_v[i] / max(rnd_v[i], 1e-9)
        ax2.text(
            bar.get_x() + bar.get_width() / 2 + 0.06, bar.get_height() * 1.25,
            f"{ratio:.1f}x", ha="center", va="bottom", fontsize=8.2, color="#8C510A", fontweight="bold",
        )

    ax2.set_yscale("log")
    ax2.set_ylim(1e-5, 0.08)
    ax2.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax2.set_yticklabels(["1e-5", "1e-4", "1e-3", "1e-2"])
    ax2.minorticks_off()
    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl in targets])
    ax2.set_ylabel("Mean Single-Unit |Delta NLL| (log)")
    ax2.set_title("(b) Energy-Matched Unit Ablation", pad=35)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.35,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig3_rq2_causal_patching.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4(out_dir: Path, v2_dir: Path) -> None:
    """Figure 4 in PDF: Cross-Model Linear CKA & Zoomed Atomic Universality."""
    rq3 = _read_json(v2_dir / "rq3" / "rq3_v2_results.json")
    cka_raw = np.asarray(rq3["cka"]["raw_linear_cka"], dtype=np.float64)
    cka_res = np.asarray(rq3["cka"]["label_and_logit_residualized_linear_cka"], dtype=np.float64)
    pfn_l = rq3["cka"]["pfn_layers"]
    icl_labels = ["ROW", "ICL-1", "ICL-5", "ICL-9", "ICL-11"]
    univ = rq3["latent_universality"]
    u_read = next(x for x in univ if x["pair"] == ["L11", "ICL_L11"])["metrics"]
    u_mid = next(x for x in univ if x["pair"] == ["L8", "ICL_L9"])["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.25))

    cmap = plt.get_cmap("viridis")
    for i in range(len(pfn_l)):
        for j in range(len(icl_labels)):
            vr = cka_raw[i, j]
            vs = cka_res[i, j]
            rect = plt.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=cmap(vr), edgecolor="white", linewidth=0.7)
            ax1.add_patch(rect)
            tc = "white" if vr < 0.62 else "black"
            ax1.text(
                j, i - 0.13, f"{vr:.2f}", ha="center", va="center",
                color=tc, fontsize=8.4, fontweight="bold" if vr > 0.75 else "normal",
            )
            ax1.text(j, i + 0.21, f"({vs:.2f})", ha="center", va="center", color=tc, fontsize=8.2)

    ax1.set_xlim(-0.5, len(icl_labels) - 0.5)
    ax1.set_ylim(len(pfn_l) - 0.5, -0.5)
    ax1.set_xticks(np.arange(len(icl_labels)))
    ax1.set_xticklabels(icl_labels)
    ax1.set_yticks(np.arange(len(pfn_l)))
    ax1.set_yticklabels(pfn_l)
    ax1.set_xlabel("TabICLv2 Layers")
    ax1.set_ylabel("TabPFN-v2 Layers")
    ax1.set_title("(a) CKA: Raw & (Residualized)", pad=12)

    # Panel (b): Zoomed atomic dictionary matching (0..0.22) so SAE <= Random SAE is unmistakable!
    keys = [
        ("batch_topk_sae", "BTK\nSAE"),
        ("topk_sae", "TopK\nSAE"),
        ("random_sae", "Random\nSAE"),
        ("pca_matched192", "PCA\n(192)"),
    ]
    xk = np.arange(len(keys))
    w = 0.20
    em_mid = [u_mid[k]["excess_mmc"] for k, _ in keys]
    eh_mid = [u_mid[k]["excess_hungarian"] for k, _ in keys]
    em_rd = [u_read[k]["excess_mmc"] for k, _ in keys]
    eh_rd = [u_read[k]["excess_hungarian"] for k, _ in keys]

    ax2.axhline(u_read["random_sae"]["excess_mmc"], color=C_SAE, ls="--", lw=1.0, alpha=0.8)
    ax2.axhline(u_read["random_sae"]["excess_hungarian"], color=C_ICL, ls=":", lw=1.0, alpha=0.8)

    ax2.bar(xk - 1.5 * w, em_mid, width=w, color=C_RAW, edgecolor="black", lw=0.4, label="L8-L9 MMC")
    ax2.bar(xk - 0.5 * w, eh_mid, width=w, color=C_PFN, edgecolor="black", lw=0.4, label="L8-L9 Hung.")
    ax2.bar(xk + 0.5 * w, em_rd, width=w, color=C_SAE, edgecolor="black", lw=0.4, label="L11 MMC")
    ax2.bar(xk + 1.5 * w, eh_rd, width=w, color=C_ICL, edgecolor="black", lw=0.4, label="L11 Hung.")

    raw_rd = u_read["raw_neurons"]["excess_mmc"]
    ax2.text(
        0.03, 0.94, f"SAEs <= Random Null\n(Raw Neurons = {raw_rd:.2f})",
        transform=ax2.transAxes, va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.94),
    )
    ax2.set_xticks(xk)
    ax2.set_xticklabels([lbl for _, lbl in keys])
    ax2.set_ylabel("Null-Corrected Excess Corr.")
    ax2.set_ylim(0.0, 0.235)
    ax2.set_title("(b) Atomic Matching (Zoomed)", pad=35)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=0.9, handletextpad=0.35,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig4_rq3_universality.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5(out_dir: Path, v2_dir: Path) -> None:
    """Figure 5 in PDF: Stream-Matched Steering & 4-Way SAE Mechanistic Bridge."""
    rq4a = _read_json(v2_dir / "rq4a" / "rq4a_v2_results.json")
    sel_rows = [r for r in rq4a["val_selected_test_rows"] if r["selection_rule"] == "val_max_worst_group"]
    ent = rq4a["entanglement"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.3))

    # Panel (a): Stream-matched |cos(v_flip, v_causal)| vs Held-Out Mean-Diff Worst-Group AUROC
    targets = [
        ("tabpfn_v2", "L5", "query", "PFN\nL5"),
        ("tabpfn_v2", "L11", "query", "PFN\nL11"),
        ("tabicl_v2", "ROW", "all", "ROW\n(full)"),
        ("tabicl_v2", "ROW", "query", "ROW\n(qry)"),
        ("tabicl_v2", "ICL_L5", "query", "ICL\nL5"),
        ("tabicl_v2", "ICL_L9", "query", "ICL\nL9"),
        ("tabicl_v2", "ICL_L11", "query", "ICL\nL11"),
    ]
    xt = np.arange(len(targets))
    cos_v, cos_lo, cos_hi = [], [], []
    md_v, md_lo, md_hi = [], [], []
    for m, l, s, _ in targets:
        ek = ent[f"{m}|{l}|{s}"]
        cv = float(ek["cos_flip_causal_global"])
        c0, c1 = ek["cos_flip_causal_ci95"]
        cos_v.append(cv); cos_lo.append(max(0.0, cv - c0)); cos_hi.append(max(0.0, c1 - cv))

        rmd = next(r for r in sel_rows if r["model"] == m and r["layer"] == l and r["scope"] == s and r["method"] == "mean_diff")
        mv = float(rmd["test_worst_group_auc"])
        md_v.append(mv)
        md_lo.append(max(0.0, mv - float(rmd["test_worst_group_ci95_lo"])))
        md_hi.append(max(0.0, float(rmd["test_worst_group_ci95_hi"]) - mv))

    w = 0.36
    ax1.bar(xt - w / 2, cos_v, width=w, yerr=[cos_lo, cos_hi], capsize=2.0, color=C_COS, edgecolor="black", lw=0.45, label="Alignment |cos|")
    ax1.bar(xt + w / 2, md_v, width=w, yerr=[md_lo, md_hi], capsize=2.0, color=C_LIN, edgecolor="black", lw=0.45, label="Mean-Diff Worst-Group")

    ax1.set_xticks(xt)
    ax1.set_xticklabels([lbl for _, _, _, lbl in targets])
    ax1.set_ylabel("Cosine / Worst-Group AUROC")
    ax1.set_ylim(0.0, 1.06)
    ax1.set_title("(a) Stream Alignment vs. Debiasing", pad=22)
    ax1.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=1.0, handletextpad=0.4,
    )

    # Panel (b): 4-Way SAE Mechanistic Bridge isolating ReLU sign blindness
    bridge = [
        ("unsteered", "Unst."),
        ("random_subspace_proj", "Rand"),
        ("sae_clamp_orth", "Clamp\nOrth"),
        ("sae_clamp", "SAE\nClamp"),
        ("sae_qr_proj", "SAE\nQR"),
        ("mean_diff", "Mean\nDiff"),
    ]
    xb = np.arange(len(bridge))
    wb = 0.36
    l5_wg, l5_lo, l5_hi, l9_wg, l9_lo, l9_hi = [], [], [], [], [], []
    for meth, _ in bridge:
        r5 = next(r for r in sel_rows if r["model"] == "tabicl_v2" and r["layer"] == "ICL_L5" and r["scope"] == "query" and r["method"] == meth)
        r9 = next(r for r in sel_rows if r["model"] == "tabicl_v2" and r["layer"] == "ICL_L9" and r["scope"] == "query" and r["method"] == meth)
        v5, v9 = float(r5["test_worst_group_auc"]), float(r9["test_worst_group_auc"])
        l5_wg.append(v5); l5_lo.append(max(0.0, v5 - float(r5["test_worst_group_ci95_lo"]))); l5_hi.append(max(0.0, float(r5["test_worst_group_ci95_hi"]) - v5))
        l9_wg.append(v9); l9_lo.append(max(0.0, v9 - float(r9["test_worst_group_ci95_lo"]))); l9_hi.append(max(0.0, float(r9["test_worst_group_ci95_hi"]) - v9))

    ax2.bar(xb - wb / 2, l5_wg, width=wb, yerr=[l5_lo, l5_hi], capsize=2.0, color=C_ICL, edgecolor="black", lw=0.45, label="TabICLv2 ICL-5")
    ax2.bar(xb + wb / 2, l9_wg, width=wb, yerr=[l9_lo, l9_hi], capsize=2.0, color=C_PFN, edgecolor="black", lw=0.45, label="TabICLv2 ICL-9")

    ax2.annotate(
        "ReLU sign blindness\n(active orth stays <=0.06)",
        (2, 0.075),
        xytext=(1.75, 0.34),
        ha="center",
        fontsize=8.2,
        color="#333333",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bridge])
    ax2.set_ylabel("Held-Out Worst-Group AUROC")
    ax2.set_ylim(0.0, 0.80)
    ax2.set_title("(b) 4-Way SAE Mechanistic Bridge", pad=22)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        frameon=False, columnspacing=1.0, handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_dir / "fig5_rq4a_spurious_steering.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6(out_dir: Path, v2_dir: Path) -> None:
    """Figure 6 in PDF: OpenML-CC18 Summary Band & Per-Dataset Transfer Difference."""
    per_sg = _read_csv(v2_dir / "rq4b" / "rq4b_v2_per_split_geometry.csv")
    per_pd = _read_csv(v2_dir / "rq4b" / "rq4b_v2_per_dataset_5seed_mean.csv")
    datasets = list(dict.fromkeys(r["dataset"] for r in per_sg))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.25))

    pfn_layers = ["L0", "L2", "L5", "L8", "L11"]
    icl_layers = ["ROW", "ICL_L1", "ICL_L5", "ICL_L9", "ICL_L11"]
    x = np.arange(5)

    pfn_all, icl_all = [], []
    for ds in datasets:
        yp = [float(np.mean([float(r["erank"]) for r in per_sg if r["model"] == "tabpfn_v2" and r["layer"] == l and r["dataset"] == ds])) for l in pfn_layers]
        yi = [float(np.mean([float(r["erank"]) for r in per_sg if r["model"] == "tabicl_v2" and r["layer"] == l and r["dataset"] == ds])) for l in icl_layers]
        pfn_all.append(yp)
        icl_all.append(yi)

    pfn_arr = np.asarray(pfn_all)
    icl_arr = np.asarray(icl_all)
    yp_m, yp_s = pfn_arr.mean(axis=0), pfn_arr.std(axis=0, ddof=1)
    yi_m, yi_s = icl_arr.mean(axis=0), icl_arr.std(axis=0, ddof=1)

    ax1.plot(x, yi_m, marker="o", color=C_ICL, lw=2.1, ms=4.8, label="TabICLv2 (Mean +/- SD)")
    ax1.fill_between(x, np.maximum(0, yi_m - yi_s), yi_m + yi_s, color=C_ICL, alpha=0.16)
    ax1.plot(x, yp_m, marker="s", color=C_PFN, lw=2.1, ms=4.8, label="TabPFN-v2 (Mean +/- SD)")
    ax1.fill_between(x, np.maximum(0, yp_m - yp_s), yp_m + yp_s, color=C_PFN, alpha=0.16)

    sonar_l11 = float(np.mean([float(r["erank"]) for r in per_sg if r["model"] == "tabpfn_v2" and r["layer"] == "L11" and r["dataset"] == "sonar"]))
    ax1.annotate(
        f"sonar (60 feats):\nL11 eRank = {sonar_l11:.2f}",
        (4, sonar_l11),
        xytext=(1.75, 11.2),
        fontsize=8.2,
        color=C_PFN,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color=C_PFN, lw=0.75),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Early", "Early-\nMid", "Mid", "Late-\nMid", "Readout"])
    ax1.set_ylabel("Per-Dataset Effective Rank")
    ax1.set_ylim(0, 40)
    ax1.set_title("(a) OpenML-CC18 Rank Compression", pad=35)
    ax1.grid(True, alpha=0.25, lw=0.5)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1,
        frameon=False, handletextpad=0.4,
    )

    # Panel (b): Per-dataset paired difference (Zero-Shot SAE - Train-Fit PCA-32 Loss Recovered, pp)
    short_ds = {
        "credit-g": "credit-g",
        "diabetes": "diabetes",
        "spambase": "spambase",
        "tic-tac-toe": "tic-tac",
        "ionosphere": "ionosph.",
        "sonar": "sonar",
        "wdbc": "wdbc",
        "kc1": "kc1",
        "pc1": "pc1",
        "pc3": "pc3",
        "blood-transfusion": "blood",
        "qsar-biodeg": "qsar",
    }
    yd = np.arange(len(datasets))
    ax2.axvline(0.0, color="#222222", ls="--", lw=1.0)

    for m, l, col, mk, lbl in [
        ("tabpfn_v2", "L11", C_PFN, "o", "PFN L11 (p=0.18)"),
        ("tabicl_v2", "ICL_L9", C_SAE, "^", "ICL-9 (p=0.98)"),
        ("tabicl_v2", "ROW", C_ICL, "s", "ICL ROW (p<0.001)"),
    ]:
        deltas = []
        for ds in datasets:
            rec = next(r for r in per_pd if r["model"] == m and r["layer"] == l and int(r["k"]) == 32 and r["dataset"] == ds)
            deltas.append((float(rec["sae_zero_shot_lr"]) - float(rec["train_fit_pca_lr"])) * 100.0)
        ax2.scatter(deltas, yd, c=col, marker=mk, s=36, alpha=0.9, edgecolors="black", linewidths=0.45, label=lbl, zorder=3)

    ax2.invert_yaxis()
    ax2.set_yticks(yd)
    ax2.set_yticklabels([short_ds.get(d, d) for d in datasets])
    ax2.set_xlabel("LR Gap: Zero-Shot SAE - Train-PCA (pp)")
    ax2.set_xlim(-54, 10)
    ax2.set_title("(b) Zero-Shot Transfer vs. Train-PCA", pad=35)
    ax2.grid(True, alpha=0.25, lw=0.5)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
        frameon=False, columnspacing=0.8, handletextpad=0.3,
    )

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_dir / "fig6_rq4b_openml_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate all 6 vector PDF figures from verified v2 outputs.")
    parser.add_argument("--v2_dir", type=str, default=None, help="Directory containing verified v2 outputs (default: outputs/v2_rigorous).")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for figure PDFs (default: paper/figures).")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    v2_dir = Path(args.v2_dir) if args.v2_dir else root / "outputs" / "v2_rigorous"
    out_dir = Path(args.out_dir) if args.out_dir else root / "paper" / "figures"
    if not v2_dir.is_absolute(): v2_dir = (root / v2_dir).resolve()
    if not out_dir.is_absolute(): out_dir = (root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(out_dir, v2_dir)
    make_fig2(out_dir, v2_dir)
    make_fig3(out_dir, v2_dir)
    make_fig4(out_dir, v2_dir)
    make_fig5(out_dir, v2_dir)
    make_fig6(out_dir, v2_dir)
    print(f"Generated all 6 redesigned 2-panel vector PDF figures in {out_dir}")


if __name__ == "__main__":
    main()
